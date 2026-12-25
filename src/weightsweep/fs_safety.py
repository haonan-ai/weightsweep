"""Filesystem safety primitives: hardlink-aware physical byte accounting, broken/circular
symlink handling, active process FD/mmap lock detection, and uv symlink-mode detection.
"""

from __future__ import annotations

import os
import re
import shutil
import stat
import subprocess
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class TreeMetrics:
    """Exact logical, physical, and true-reclaimable byte metrics for a file or directory tree."""

    logical_bytes: int = 0
    physical_bytes: int = 0
    reclaimable_bytes: int = 0
    file_count: int = 0
    broken_symlinks: list[str] = field(default_factory=list)
    permission_errors: list[str] = field(default_factory=list)
    shared_hardlink_files: int = 0
    shared_hardlink_bytes: int = 0
    latest_mtime: float = 0.0
    latest_atime: float = 0.0
    _latest_dir_mtime: float = 0.0
    inodes: dict[tuple[int, int], tuple[int, int, int]] = field(default_factory=dict)
    # (st_dev, st_ino) -> (st_size, st_nlink, internal_ref_count)


def measure_path(target: Path) -> TreeMetrics:
    """Measure a file, symlink, or directory tree without following symlinks (immune to cycles)."""
    metrics = TreeMetrics()
    _walk_into(target, metrics)
    physical = 0
    reclaimable = 0
    shared_files = 0
    shared_bytes = 0
    for (_dev, _ino), (size, nlink, internal_refs) in metrics.inodes.items():
        physical += size
        if nlink <= 1 or internal_refs >= nlink:
            reclaimable += size
        else:
            shared_files += 1
            shared_bytes += size
    metrics.physical_bytes = physical
    metrics.reclaimable_bytes = reclaimable
    metrics.shared_hardlink_files = shared_files
    metrics.shared_hardlink_bytes = shared_bytes
    if metrics.latest_mtime <= 0.0 and metrics._latest_dir_mtime > 0.0:
        metrics.latest_mtime = metrics._latest_dir_mtime
    return metrics


def _record_stat(st: os.stat_result, metrics: TreeMetrics) -> None:
    metrics.file_count += 1
    size = st.st_size
    metrics.logical_bytes += size
    if st.st_mtime > metrics.latest_mtime:
        metrics.latest_mtime = st.st_mtime
    if st.st_atime > metrics.latest_atime:
        metrics.latest_atime = st.st_atime

    ino = st.st_ino
    dev = st.st_dev
    nlink = max(1, st.st_nlink)
    if ino == 0:
        # Fallback for filesystems that report st_ino == 0
        fake_key = (-1, metrics.file_count)
        metrics.inodes[fake_key] = (size, 1, 1)
        return
    key = (dev, ino)
    prev = metrics.inodes.get(key)
    if prev is None:
        metrics.inodes[key] = (size, nlink, 1)
    else:
        metrics.inodes[key] = (prev[0], prev[1], prev[2] + 1)


def _walk_into(target: Path, metrics: TreeMetrics) -> None:
    try:
        st = os.lstat(target)
    except PermissionError:
        metrics.permission_errors.append(str(target))
        return
    except OSError:
        return

    mode = st.st_mode
    if stat.S_ISLNK(mode):
        metrics.file_count += 1
        if st.st_mtime > metrics.latest_mtime:
            metrics.latest_mtime = st.st_mtime
        if not _symlink_target_exists(target):
            metrics.broken_symlinks.append(str(target))
        return

    if stat.S_ISREG(mode):
        _record_stat(st, metrics)
        return

    if not stat.S_ISDIR(mode):
        return

    if st.st_mtime > metrics._latest_dir_mtime:
        metrics._latest_dir_mtime = st.st_mtime

    stack: list[str] = [str(target)]
    while stack:
        current_dir = stack.pop()
        try:
            with os.scandir(current_dir) as it:
                for entry in it:
                    try:
                        est = entry.stat(follow_symlinks=False)
                    except PermissionError:
                        metrics.permission_errors.append(entry.path)
                        continue
                    except OSError:
                        continue

                    emode = est.st_mode
                    if stat.S_ISLNK(emode):
                        metrics.file_count += 1
                        if est.st_mtime > metrics._latest_dir_mtime:
                            metrics._latest_dir_mtime = est.st_mtime
                        if not _symlink_target_exists(Path(entry.path)):
                            metrics.broken_symlinks.append(entry.path)
                    elif stat.S_ISREG(emode):
                        if est.st_nlink == 0 or est.st_ino == 0:
                            # On Windows, DirEntry.stat() uses cached WIN32_FIND_DATA where
                            # st_nlink is 0; os.lstat() queries GetFileInformationByHandle
                            # for true NTFS hardlink count (nNumberOfLinks), st_dev, and st_ino.
                            try:
                                est = os.lstat(entry.path)
                            except OSError:
                                pass
                        _record_stat(est, metrics)
                    elif stat.S_ISDIR(emode):
                        if est.st_mtime > metrics._latest_dir_mtime:
                            metrics._latest_dir_mtime = est.st_mtime
                        stack.append(entry.path)
        except PermissionError:
            metrics.permission_errors.append(current_dir)
        except OSError:
            continue


def _symlink_target_exists(link_path: Path) -> bool:
    """Return False for broken or circular symlinks."""
    try:
        os.stat(link_path)
        return True
    except OSError:
        return False


def compute_aggregate_inode_totals(
    inodes_per_item: list[dict[tuple[int, int], tuple[int, int, int]]],
) -> tuple[int, int, int]:
    """Aggregate unique (physical_bytes, reclaimable_bytes, shared_hardlink_bytes) across items.

    Properly accounts for two cache items sharing hardlinks with each other vs external envs.
    """
    merged: dict[tuple[int, int], tuple[int, int, int]] = {}
    synthetic_idx = 0
    for item_map in inodes_per_item:
        for (dev, ino), (size, nlink, refs) in item_map.items():
            if dev == -1:
                synthetic_idx += 1
                merged[(-1, synthetic_idx)] = (size, nlink, refs)
                continue
            key = (dev, ino)
            prev = merged.get(key)
            if prev is None:
                merged[key] = (size, nlink, refs)
            else:
                merged[key] = (prev[0], prev[1], prev[2] + refs)

    physical = 0
    reclaimable = 0
    shared = 0
    for (_dev, _ino), (size, nlink, total_refs) in merged.items():
        physical += size
        if nlink <= 1 or total_refs >= nlink:
            reclaimable += size
        else:
            shared += size
    return physical, reclaimable, shared


def detect_open_file_locks(watched_roots: list[Path]) -> dict[tuple[int, int], set[int]]:
    """Return `(st_dev, st_ino) -> {pids}` for files currently open or mmap'd under watched_roots.

    Uses `/proc/<pid>/fd` and `/proc/<pid>/maps` on Linux (fast, zero subprocess overhead),
    with a bounded `lsof` fallback on macOS/BSD when `/proc` is unavailable.
    """
    resolved_prefixes: list[str] = []
    for r in watched_roots:
        try:
            if r.exists():
                resolved_prefixes.append(str(r.resolve()))
        except OSError:
            continue
    if not resolved_prefixes:
        return {}

    prefix_tuple = tuple(p.rstrip(os.sep) + os.sep for p in resolved_prefixes)
    exact_set = {p.rstrip(os.sep) for p in resolved_prefixes}
    locks: dict[tuple[int, int], set[int]] = {}

    proc_root = Path("/proc")
    if proc_root.is_dir():
        try:
            with os.scandir(proc_root) as proc_it:
                for entry in proc_it:
                    if not entry.name.isdigit():
                        continue
                    pid = int(entry.name)
                    fd_dir = Path(entry.path) / "fd"
                    try:
                        with os.scandir(fd_dir) as fd_it:
                            for fd_entry in fd_it:
                                if fd_entry.name in ("0", "1", "2"):
                                    continue
                                try:
                                    target = os.readlink(fd_entry.path)
                                except OSError:
                                    continue
                                if target in exact_set or target.startswith(prefix_tuple):
                                    try:
                                        st = os.stat(target)
                                        if st.st_ino:
                                            locks.setdefault((st.st_dev, st.st_ino), set()).add(pid)
                                    except OSError:
                                        continue
                    except OSError:
                        pass

                    maps_file = Path(entry.path) / "maps"
                    try:
                        text = maps_file.read_text(encoding="utf-8", errors="ignore")
                        for line in text.splitlines():
                            slash_idx = line.find("/")
                            if slash_idx == -1:
                                continue
                            mpath = line[slash_idx:].strip()
                            if mpath.endswith(" (deleted)"):
                                mpath = mpath[: -len(" (deleted)")]
                            if mpath in exact_set or mpath.startswith(prefix_tuple):
                                try:
                                    st = os.stat(mpath)
                                    if st.st_ino:
                                        locks.setdefault((st.st_dev, st.st_ino), set()).add(pid)
                                except OSError:
                                    continue
                    except OSError:
                        pass
        except OSError:
            pass
        return locks

    # Fallback for macOS / BSD without /proc
    lsof_bin = shutil.which("lsof")
    if lsof_bin and os.name != "nt":
        existing = [p for p in exact_set if os.path.exists(p)]
        if existing:
            try:
                cp = subprocess.run(
                    [lsof_bin, "-F", "pn", "--", *existing[:8]],
                    capture_output=True,
                    text=True,
                    timeout=3,
                    check=False,
                )
                cur_pid: int | None = None
                for line in cp.stdout.splitlines():
                    if line.startswith("p") and line[1:].isdigit():
                        cur_pid = int(line[1:])
                    elif line.startswith("n") and cur_pid is not None:
                        fpath = line[1:]
                        if fpath in exact_set or fpath.startswith(prefix_tuple):
                            try:
                                st = os.stat(fpath)
                                if st.st_ino:
                                    locks.setdefault((st.st_dev, st.st_ino), set()).add(cur_pid)
                            except OSError:
                                continue
            except (OSError, subprocess.TimeoutExpired):
                pass
    return locks


def find_locking_pids_for_inodes(
    item_inodes: dict[tuple[int, int], tuple[int, int, int]],
    global_locks: dict[tuple[int, int], set[int]],
) -> list[int]:
    """Return sorted list of PIDs holding open any inode inside `item_inodes`."""
    if not global_locks or not item_inodes:
        return []
    pids: set[int] = set()
    for key in item_inodes:
        locked = global_locks.get(key)
        if locked:
            pids.update(locked)
    return sorted(pids)


def detect_uv_symlink_mode(
    *,
    env: dict[str, str] | None = None,
    home_dir: Path | None = None,
) -> tuple[bool, str]:
    """Detect whether `uv` is configured with `link-mode = "symlink"`, which makes deleting
    cached wheel archives break live virtual environments.
    """
    environ = os.environ if env is None else env
    link_env = environ.get("UV_LINK_MODE", "").strip().lower()
    if link_env == "symlink":
        return True, "UV_LINK_MODE=symlink environment variable is active"

    home = Path.home() if home_dir is None else home_dir
    xdg_cfg = Path(environ.get("XDG_CONFIG_HOME") or (home / ".config"))
    candidates = [
        xdg_cfg / "uv" / "uv.toml",
        home / ".config" / "uv" / "uv.toml",
    ]
    if environ.get("APPDATA"):
        candidates.append(Path(environ["APPDATA"]) / "uv" / "uv.toml")

    link_re = re.compile(r'^\s*link-mode\s*=\s*["\']symlink["\']', re.IGNORECASE | re.MULTILINE)
    for cfg in candidates:
        try:
            if cfg.is_file():
                content = cfg.read_text(encoding="utf-8", errors="ignore")
                if link_re.search(content):
                    return True, f"link-mode = 'symlink' configured in {cfg}"
        except OSError:
            continue
    return False, ""
