"""Zero-dependency persistent whitelist (`keep.toml`) configuration manager."""

from __future__ import annotations

import fnmatch
import os
import re
import tempfile
from pathlib import Path

from weightsweep.models import CacheItem

_STRING_ITEM_RE = re.compile(r'"((?:[^"\\]|\\.)*)"|\'([^\']*)\'')


def resolve_config_dir(
    *,
    env: dict[str, str] | None = None,
    home_dir: Path | None = None,
) -> Path:
    """Resolve weightsweep config directory respecting WEIGHTSWEEP_CONFIG_DIR and XDG_CONFIG_HOME."""
    environ = os.environ if env is None else env
    override = environ.get("WEIGHTSWEEP_CONFIG_DIR")
    if override:
        return Path(override).expanduser()
    home = Path.home() if home_dir is None else home_dir
    xdg = environ.get("XDG_CONFIG_HOME")
    if xdg:
        return Path(xdg).expanduser() / "weightsweep"
    if os.name == "nt" and environ.get("APPDATA"):
        return Path(environ["APPDATA"]) / "weightsweep"
    return home / ".config" / "weightsweep"


def resolve_quarantine_base(
    *,
    env: dict[str, str] | None = None,
    home_dir: Path | None = None,
) -> Path:
    """Resolve default quarantine storage directory."""
    environ = os.environ if env is None else env
    override = environ.get("WEIGHTSWEEP_QUARANTINE_DIR")
    if override:
        return Path(override).expanduser()
    home = Path.home() if home_dir is None else home_dir
    xdg_data = environ.get("XDG_DATA_HOME")
    if xdg_data:
        return Path(xdg_data).expanduser() / "weightsweep" / "quarantine"
    if os.name == "nt" and environ.get("LOCALAPPDATA"):
        return Path(environ["LOCALAPPDATA"]) / "weightsweep" / "quarantine"
    return home / ".local" / "share" / "weightsweep" / "quarantine"


def keep_file_path(
    *,
    config_dir: Path | None = None,
    env: dict[str, str] | None = None,
    home_dir: Path | None = None,
) -> Path:
    base = config_dir if config_dir is not None else resolve_config_dir(env=env, home_dir=home_dir)
    return base / "keep.toml"


def load_keep_patterns(
    *,
    config_dir: Path | None = None,
    env: dict[str, str] | None = None,
    home_dir: Path | None = None,
) -> list[str]:
    """Load whitelist patterns from `keep.toml` (Python 3.10+ zero-dependency parser)."""
    path = keep_file_path(config_dir=config_dir, env=env, home_dir=home_dir)
    if not path.is_file():
        return []
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError:
        return []

    # Strip full-line and trailing comments outside quotes conservatively
    cleaned_lines: list[str] = []
    for line in raw.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        cleaned_lines.append(line)
    joined = "\n".join(cleaned_lines)

    m = re.search(r"patterns\s*=\s*\[(.*?)\]", joined, flags=re.DOTALL)
    if not m:
        return []
    body = m.group(1)
    patterns: list[str] = []
    for sm in _STRING_ITEM_RE.finditer(body):
        dq, sq = sm.group(1), sm.group(2)
        if dq is not None:
            val = dq.replace('\\"', '"').replace("\\\\", "\\")
        else:
            val = sq or ""
        val = val.strip()
        if val and val not in patterns:
            patterns.append(val)
    return patterns


def save_keep_patterns(
    patterns: list[str],
    *,
    config_dir: Path | None = None,
    env: dict[str, str] | None = None,
    home_dir: Path | None = None,
) -> Path:
    """Atomically write deduplicated whitelist patterns to `keep.toml` without clobbering."""
    path = keep_file_path(config_dir=config_dir, env=env, home_dir=home_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    deduped: list[str] = []
    for p in patterns:
        s = p.strip()
        if s and s not in deduped:
            deduped.append(s)

    lines = [
        "# weightsweep persistent protection whitelist",
        "# Patterns match against model label, ecosystem:label, item_id, or file path glob.",
        "patterns = [",
    ]
    for pat in deduped:
        escaped = pat.replace("\\", "\\\\").replace('"', '\\"')
        lines.append(f'  "{escaped}",')
    lines.append("]")
    content = "\n".join(lines) + "\n"

    fd, tmp_name = tempfile.mkstemp(prefix=".keep_", suffix=".toml", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise
    return path


def add_keep_pattern(
    pattern: str,
    *,
    config_dir: Path | None = None,
    env: dict[str, str] | None = None,
    home_dir: Path | None = None,
) -> tuple[bool, list[str]]:
    """Add a pattern to `keep.toml`, preserving all previously stored patterns."""
    cleaned = pattern.strip()
    if not cleaned:
        raise ValueError("Keep pattern must not be empty.")
    existing = load_keep_patterns(config_dir=config_dir, env=env, home_dir=home_dir)
    if cleaned in existing:
        return False, existing
    updated = [*existing, cleaned]
    save_keep_patterns(updated, config_dir=config_dir, env=env, home_dir=home_dir)
    return True, updated


def remove_keep_pattern(
    pattern: str,
    *,
    config_dir: Path | None = None,
    env: dict[str, str] | None = None,
    home_dir: Path | None = None,
) -> tuple[bool, list[str]]:
    """Remove a pattern from `keep.toml`, preserving remaining patterns."""
    cleaned = pattern.strip()
    existing = load_keep_patterns(config_dir=config_dir, env=env, home_dir=home_dir)
    if cleaned not in existing:
        return False, existing
    updated = [p for p in existing if p != cleaned]
    save_keep_patterns(updated, config_dir=config_dir, env=env, home_dir=home_dir)
    return True, updated


def match_keep_pattern(item: CacheItem, patterns: list[str]) -> str | None:
    """Return the matching keep pattern if `item` is protected by the whitelist, else None."""
    if not patterns:
        return None
    candidates = [
        item.label,
        f"{item.ecosystem}:{item.label}",
        item.item_id,
        item.path,
    ]
    if item.model_family:
        candidates.append(item.model_family)
    lowered_candidates = [c.lower() for c in candidates]
    for pat in patterns:
        pl = pat.lower()
        has_glob = any(ch in pl for ch in ("*", "?", "["))
        for cand in lowered_candidates:
            if has_glob:
                if fnmatch.fnmatchcase(cand, pl):
                    return pat
            else:
                if pl == cand or pl in cand:
                    return pat
    return None
