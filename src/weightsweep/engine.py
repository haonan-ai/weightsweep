"""Core orchestration engine for weightsweep: scan, audit, LRU/safe cleanup, quarantine, and restore."""

from __future__ import annotations

import json
import os
import secrets
import shutil
import stat
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from weightsweep.adapters import (
    AdapterScanResult,
    discover_ecosystem_roots,
    parse_targets,
    scan_ecosystem,
)
from weightsweep.config import load_keep_patterns, match_keep_pattern, resolve_quarantine_base
from weightsweep.duplicates import compute_sha256, detect_cross_ecosystem_duplicates
from weightsweep.fs_safety import compute_aggregate_inode_totals, detect_open_file_locks
from weightsweep.models import (
    AuditFinding,
    CacheItem,
    CleanAction,
    CleanReport,
    ScanReport,
)
from weightsweep.units import format_size


def _utc_iso_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def run_scan(
    *,
    targets: str | list[str] | None = None,
    custom_roots: list[Path] | None = None,
    warn_over_bytes: int | None = None,
    env: dict[str, str] | None = None,
    home_dir: Path | None = None,
    now_epoch: float | None = None,
    detect_locks: bool = True,
    min_duplicate_bytes: int = 64 * 1024,
) -> tuple[ScanReport, dict[str, dict[tuple[int, int], tuple[int, int, int]]]]:
    """Scan all requested cache ecosystems and return `(ScanReport, item_inodes_map)`."""
    t0 = time.perf_counter()
    target_list = parse_targets(targets) if isinstance(targets, (str, type(None))) else list(targets)

    roots_by_target: dict[str, list[Path]] = {
        t: discover_ecosystem_roots(t, custom_roots=custom_roots, env=env, home_dir=home_dir)
        for t in target_list
    }
    all_roots = [r for rlist in roots_by_target.values() for r in rlist]
    global_locks = detect_open_file_locks(all_roots) if (detect_locks and all_roots) else {}

    adapter_results: list[AdapterScanResult] = []
    all_items: list[CacheItem] = []
    all_findings: list[AuditFinding] = []
    all_item_inodes: dict[str, dict[tuple[int, int], tuple[int, int, int]]] = {}

    for t in target_list:
        res = scan_ecosystem(
            t,
            roots_by_target[t],
            global_locks=global_locks,
            env=env,
            home_dir=home_dir,
            now_epoch=now_epoch,
        )
        adapter_results.append(res)
        all_items.extend(res.items)
        all_findings.extend(res.findings)
        all_item_inodes.update(res.item_inodes)

    duplicates = detect_cross_ecosystem_duplicates(all_items, min_weight_bytes=min_duplicate_bytes)
    for dup in duplicates:
        eco_str = " + ".join(dup.ecosystems)
        kind_desc = "Byte-identical SHA-256 weight" if dup.match_type == "exact_sha256" else "Same model family"
        key_disp = dup.key[:16] + "..." if dup.match_type == "exact_sha256" else dup.key
        all_findings.append(
            AuditFinding(
                severity="info",
                code="CROSS_ECO_DUPLICATE",
                ecosystem="cross",
                title=(
                    f"{kind_desc} duplicated across [{eco_str}]: {key_disp} "
                    f"({format_size(dup.redundant_bytes)} redundant)"
                ),
                path=str(dup.occurrences[0]["path"]) if dup.occurrences else "",
                reclaimable_bytes=dup.redundant_bytes,
                recommendation="Consolidate shared GGUF/safetensors weights or prune unused ecosystem copies.",
            )
        )

    total_logical = sum(s.summary.logical_bytes for s in adapter_results)
    total_phys, _raw_reclaim, total_shared = compute_aggregate_inode_totals(list(all_item_inodes.values()))
    safe_inodes = [
        all_item_inodes.get(i.item_id, {})
        for i in all_items
        if i.safety == "safe" and not i.active_lock_pids
    ]
    _sp, total_safe_reclaim, _ss = compute_aggregate_inode_totals(safe_inodes)

    reclaimable_inodes = [
        all_item_inodes.get(i.item_id, {})
        for i in all_items
        if i.safety in ("safe", "cache") and not i.active_lock_pids
    ]
    _rp, total_reclaim, _rs = compute_aggregate_inode_totals(reclaimable_inodes)

    over_budget = bool(warn_over_bytes is not None and total_phys > warn_over_bytes)
    if over_budget and warn_over_bytes is not None:
        excess = total_phys - warn_over_bytes
        all_findings.insert(
            0,
            AuditFinding(
                severity="error",
                code="DISK_BUDGET_EXCEEDED",
                ecosystem="global",
                title=(
                    f"Total physical cache footprint ({format_size(total_phys)}) exceeds threshold "
                    f"({format_size(warn_over_bytes)}) by {format_size(excess)}"
                ),
                path="",
                reclaimable_bytes=min(excess, total_reclaim),
                recommendation=f"Run `weightsweep clean --max-size {format_size(warn_over_bytes).replace(' ', '')}`.",
            ),
        )

    # Sort ecosystems by physical bytes descending, items by physical bytes descending
    ecosystems = sorted(
        [r.summary for r in adapter_results],
        key=lambda s: (-s.physical_bytes, s.ecosystem),
    )
    all_items.sort(key=lambda i: (-i.physical_bytes, i.ecosystem, i.label))
    severity_rank = {"error": 0, "warning": 1, "info": 2}
    all_findings.sort(key=lambda f: (severity_rank.get(f.severity, 3), -f.reclaimable_bytes, f.code))

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    report = ScanReport(
        generated_at=_utc_iso_now(),
        duration_ms=elapsed_ms,
        ecosystems=ecosystems,
        items=all_items,
        findings=all_findings,
        duplicates=duplicates,
        total_logical_bytes=total_logical,
        total_physical_bytes=total_phys,
        total_safe_reclaimable_bytes=total_safe_reclaim,
        total_reclaimable_bytes=total_reclaim,
        total_shared_hardlink_bytes=total_shared,
        warn_over_bytes=warn_over_bytes,
        over_budget=over_budget,
    )
    return report, all_item_inodes


def run_clean(
    *,
    targets: str | list[str] | None = None,
    custom_roots: list[Path] | None = None,
    safe_only: bool = False,
    older_than_seconds: float | None = None,
    max_size_bytes: int | None = None,
    all_cache: bool = False,
    extra_keep_patterns: list[str] | None = None,
    quarantine_dir: Path | None = None,
    use_default_quarantine: bool = False,
    apply: bool = False,
    config_dir: Path | None = None,
    env: dict[str, str] | None = None,
    home_dir: Path | None = None,
    now_epoch: float | None = None,
    detect_locks: bool = True,
) -> CleanReport:
    """Plan and (only when `apply=True`) execute safe cache reclamation or quarantine."""
    now = time.time() if now_epoch is None else now_epoch
    dry_run = not apply

    # Default policy when no explicit filter is passed: conservative `--safe-only`!
    effective_safe_only = safe_only or (
        older_than_seconds is None and max_size_bytes is None and not all_cache
    )

    if effective_safe_only and older_than_seconds is None and max_size_bytes is None and not all_cache:
        mode = "safe-only"
    else:
        parts: list[str] = []
        if safe_only:
            parts.append("safe-only")
        if older_than_seconds is not None:
            parts.append(f"older-than-{int(older_than_seconds)}s")
        if max_size_bytes is not None:
            parts.append(f"max-size-{format_size(max_size_bytes).replace(' ', '')}")
        if all_cache:
            parts.append("all-cache")
        mode = "+".join(parts) or "safe-only"

    scan_report, item_inodes = run_scan(
        targets=targets,
        custom_roots=custom_roots,
        env=env,
        home_dir=home_dir,
        now_epoch=now,
        detect_locks=detect_locks,
    )

    allowed_roots: list[Path] = []
    for eco in scan_report.ecosystems:
        for r_str in eco.roots:
            try:
                allowed_roots.append(Path(r_str).resolve())
            except OSError:
                continue

    persisted_keep = load_keep_patterns(config_dir=config_dir, env=env, home_dir=home_dir)
    keep_patterns = [*persisted_keep, *(extra_keep_patterns or [])]

    planned_candidates: list[CacheItem] = []
    skipped_actions: list[CleanAction] = []

    # Separate items into eligible vs protected/skipped
    eligible_pool: list[CacheItem] = []
    for item in scan_report.items:
        matched_pat = match_keep_pattern(item, keep_patterns)
        if matched_pat is not None:
            skipped_actions.append(
                CleanAction(
                    ecosystem=item.ecosystem,
                    label=item.label,
                    kind=item.kind,
                    safety=item.safety,
                    targets=item.effective_targets(),
                    logical_bytes=item.logical_bytes,
                    reclaimable_bytes=0,
                    status="skipped_kept",
                    reason=f"Protected by whitelist pattern {matched_pat!r}",
                )
            )
            continue

        if item.active_lock_pids:
            skipped_actions.append(
                CleanAction(
                    ecosystem=item.ecosystem,
                    label=item.label,
                    kind=item.kind,
                    safety=item.safety,
                    targets=item.effective_targets(),
                    logical_bytes=item.logical_bytes,
                    reclaimable_bytes=0,
                    status="skipped_locked",
                    reason=f"Held open by active PID(s): {item.active_lock_pids}",
                )
            )
            continue

        if item.safety == "caution":
            skipped_actions.append(
                CleanAction(
                    ecosystem=item.ecosystem,
                    label=item.label,
                    kind=item.kind,
                    safety=item.safety,
                    targets=item.effective_targets(),
                    logical_bytes=item.logical_bytes,
                    reclaimable_bytes=0,
                    status="skipped_shared",
                    reason=item.notes or "Caution/shared hardlink or symlink-protected item",
                )
            )
            continue

        if item.reclaimable_bytes == 0 and item.kind != "broken_symlink":
            skipped_actions.append(
                CleanAction(
                    ecosystem=item.ecosystem,
                    label=item.label,
                    kind=item.kind,
                    safety=item.safety,
                    targets=item.effective_targets(),
                    logical_bytes=item.logical_bytes,
                    reclaimable_bytes=0,
                    status="skipped_shared",
                    reason="External hardlinks retain all physical blocks (0 B freed)",
                )
            )
            continue

        eligible_pool.append(item)

    # Filter eligible_pool according to requested cleanup strategy
    selected_ids: set[str] = set()
    cutoff_epoch = (now - older_than_seconds) if older_than_seconds is not None else None

    if effective_safe_only and not all_cache and max_size_bytes is None:
        for item in eligible_pool:
            if item.safety != "safe":
                continue
            if cutoff_epoch is not None and item.mtime > cutoff_epoch:
                continue
            planned_candidates.append(item)
            selected_ids.add(item.item_id)
    else:
        # 1. Include age-matching or `--all-cache` items first (including `safe` garbage if not excluded)
        if all_cache:
            for item in eligible_pool:
                if safe_only and item.safety != "safe":
                    continue
                if cutoff_epoch is not None and item.mtime > cutoff_epoch:
                    continue
                planned_candidates.append(item)
                selected_ids.add(item.item_id)
        elif cutoff_epoch is not None:
            for item in eligible_pool:
                if safe_only and item.safety != "safe":
                    continue
                if item.mtime <= cutoff_epoch:
                    planned_candidates.append(item)
                    selected_ids.add(item.item_id)

        # 2. If `--max-size <BUDGET>` is specified, run deterministic Two-Stage LRU eviction until within budget!
        if max_size_bytes is not None:
            current_reclaimed = _true_reclaimed_for_selection(planned_candidates, item_inodes)
            projected_remaining = max(0, scan_report.total_physical_bytes - current_reclaimed)

            if projected_remaining > max_size_bytes:
                # Order remaining pool: Stage 1 ('safe' garbage first), Stage 2 ('cache' oldest LRU first)
                remaining_pool = [i for i in eligible_pool if i.item_id not in selected_ids]
                if safe_only:
                    remaining_pool = [i for i in remaining_pool if i.safety == "safe"]
                remaining_pool.sort(
                    key=lambda i: (
                        0 if i.safety == "safe" else 1,
                        i.mtime if i.mtime > 0 else 0.0,
                        -i.reclaimable_bytes,
                        i.item_id,
                    )
                )
                for cand in remaining_pool:
                    if projected_remaining <= max_size_bytes:
                        break
                    # Parent/child deduplication runs below if a whole repo and its child blob are both selected:
                    planned_candidates.append(cand)
                    selected_ids.add(cand.item_id)
                    current_reclaimed = _true_reclaimed_for_selection(planned_candidates, item_inodes)
                    projected_remaining = max(0, scan_report.total_physical_bytes - current_reclaimed)

    # Deduplicate overlapping parent/child targets (merging child inodes into surviving parent)
    planned_candidates = _deduplicate_nested_candidate_targets(planned_candidates, item_inodes)
    planned_reclaimable = _true_reclaimed_for_selection(planned_candidates, item_inodes)

    eff_quarantine_base: Path | None = quarantine_dir
    if eff_quarantine_base is None and use_default_quarantine:
        eff_quarantine_base = resolve_quarantine_base(env=env, home_dir=home_dir)

    run_id: str | None = None
    run_dir: Path | None = None
    if eff_quarantine_base is not None and planned_candidates:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        run_id = f"{stamp}-{secrets.token_hex(3)}"
        run_dir = eff_quarantine_base.expanduser().resolve() / run_id

    planned_actions: list[CleanAction] = []
    quarantine_entries: list[dict[str, Any]] = []

    for idx, item in enumerate(planned_candidates):
        targets = item.effective_targets()
        if dry_run:
            planned_actions.append(
                CleanAction(
                    ecosystem=item.ecosystem,
                    label=item.label,
                    kind=item.kind,
                    safety=item.safety,
                    targets=targets,
                    logical_bytes=item.logical_bytes,
                    reclaimable_bytes=item.reclaimable_bytes,
                    status="planned",
                    reason=item.notes or f"Selected by {mode}",
                )
            )
            continue

        # Apply mode: validate every target lies strictly within allowed cache roots!
        try:
            for t_str in targets:
                _assert_within_allowed_roots(Path(t_str), allowed_roots)

            if run_dir is not None:
                entry_records = _quarantine_targets(
                    targets=targets,
                    item=item,
                    run_dir=run_dir,
                    item_index=idx,
                )
                quarantine_entries.extend(entry_records)
                status = "quarantined"
            else:
                _delete_targets(targets, allowed_roots=allowed_roots)
                status = "deleted"

            planned_actions.append(
                CleanAction(
                    ecosystem=item.ecosystem,
                    label=item.label,
                    kind=item.kind,
                    safety=item.safety,
                    targets=targets,
                    logical_bytes=item.logical_bytes,
                    reclaimable_bytes=item.reclaimable_bytes,
                    status=status,
                    reason=item.notes or f"Applied via {mode}",
                )
            )
        except OSError as exc:
            planned_actions.append(
                CleanAction(
                    ecosystem=item.ecosystem,
                    label=item.label,
                    kind=item.kind,
                    safety=item.safety,
                    targets=targets,
                    logical_bytes=item.logical_bytes,
                    reclaimable_bytes=0,
                    status="error",
                    reason=str(exc),
                )
            )

    if not dry_run and run_dir is not None and quarantine_entries:
        run_dir.mkdir(parents=True, exist_ok=True)
        manifest = {
            "run_id": run_id,
            "created_at": _utc_iso_now(),
            "mode": mode,
            "total_reclaimable_bytes": planned_reclaimable,
            "entries": quarantine_entries,
        }
        manifest_path = run_dir / "manifest.json"
        tmp_manifest = run_dir / ".manifest.json.tmp"
        tmp_manifest.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(tmp_manifest, manifest_path)

    succeeded_ids = {
        cand.item_id
        for cand, act in zip(planned_candidates, planned_actions, strict=True)
        if act.status in ("deleted", "quarantined")
    }
    freed_bytes = (
        0
        if dry_run
        else _true_reclaimed_for_selection(
            [c for c in planned_candidates if c.item_id in succeeded_ids],
            item_inodes,
        )
    )
    remaining = max(0, scan_report.total_physical_bytes - (planned_reclaimable if dry_run else freed_bytes))

    q_dir_out: str | None = None
    if run_dir is not None and not dry_run:
        q_dir_out = str(run_dir)
    elif eff_quarantine_base is not None:
        q_dir_out = str(eff_quarantine_base)

    return CleanReport(
        generated_at=_utc_iso_now(),
        dry_run=dry_run,
        mode=mode,
        quarantine_run_id=run_id if not dry_run else None,
        quarantine_dir=q_dir_out,
        planned_actions=planned_actions,
        skipped_actions=skipped_actions,
        total_reclaimable_bytes=planned_reclaimable,
        freed_physical_bytes=freed_bytes,
        remaining_physical_bytes=remaining,
    )


def _true_reclaimed_for_selection(
    selected: list[CacheItem],
    item_inodes: dict[str, dict[tuple[int, int], tuple[int, int, int]]],
) -> int:
    if not selected:
        return 0
    _phys, reclaim, _shared = compute_aggregate_inode_totals([item_inodes.get(i.item_id, {}) for i in selected])
    return reclaim


def _deduplicate_nested_candidate_targets(
    candidates: list[CacheItem],
    item_inodes: dict[str, dict[tuple[int, int], tuple[int, int, int]]],
) -> list[CacheItem]:
    """If both a parent repo directory and a child blob/snapshot inside it were selected, keep the parent
    and merge the child's inode map into the parent's accounting entry so physical freed bytes stay exact.
    """
    dir_owners: list[tuple[str, str]] = []
    for c in candidates:
        for t in c.effective_targets():
            p = os.path.normpath(t)
            if os.path.isdir(p) and not os.path.islink(p):
                dir_owners.append((p, c.item_id))

    filtered: list[CacheItem] = []
    for c in candidates:
        targets = [os.path.normpath(t) for t in c.effective_targets()]
        covering_owner_id: str | None = None
        all_covered = True
        for t in targets:
            matched_owner: str | None = None
            for anc_path, owner_id in dir_owners:
                if owner_id != c.item_id and t != anc_path and t.startswith(anc_path.rstrip(os.sep) + os.sep):
                    matched_owner = owner_id
                    break
            if matched_owner is None:
                all_covered = False
                break
            covering_owner_id = matched_owner

        if all_covered and covering_owner_id is not None:
            parent_map = dict(item_inodes.get(covering_owner_id, {}))
            for k, (sz, nl, refs) in item_inodes.get(c.item_id, {}).items():
                prev = parent_map.get(k)
                if prev is None:
                    parent_map[k] = (sz, nl, refs)
                else:
                    parent_map[k] = (prev[0], prev[1], prev[2] + refs)
            item_inodes[covering_owner_id] = parent_map
        else:
            filtered.append(c)
    return filtered


def _assert_within_allowed_roots(target: Path, allowed_roots: list[Path]) -> None:
    """Security boundary: refuse to touch any file or symlink outside discovered cache roots."""
    parent_resolved = target.parent.resolve()
    # Note: do NOT resolve `target` itself if `target` is a symlink (we delete the symlink, not its destination!)
    if os.path.islink(target):
        candidate_check = parent_resolved / target.name
    else:
        candidate_check = target.resolve()

    for root in allowed_roots:
        r_str = str(root).rstrip(os.sep)
        c_str = str(candidate_check)
        # Never delete the root cache directory itself, only items strictly inside it!
        if c_str.startswith(r_str + os.sep) and c_str != r_str:
            return
    raise PermissionError(f"Safety check blocked mutation outside cache roots: {target}")


def _delete_targets(targets: list[str], *, allowed_roots: list[Path]) -> None:
    root_strs = {str(r).rstrip(os.sep) for r in allowed_roots}
    for t_str in targets:
        p = Path(t_str)
        if not os.path.lexists(p):
            continue
        st = os.lstat(p)
        if stat.S_ISLNK(st.st_mode) or stat.S_ISREG(st.st_mode):
            os.unlink(p)
            _prune_empty_manifest_parents(p.parent, root_strs)
        elif stat.S_ISDIR(st.st_mode):
            shutil.rmtree(p)


def _prune_empty_manifest_parents(directory: Path, root_strs: set[str]) -> None:
    """Clean up empty leaf directories inside `manifests/` after deleting an Ollama tag manifest."""
    cur = directory
    for _ in range(4):
        try:
            resolved = str(cur.resolve()).rstrip(os.sep)
        except OSError:
            return
        if resolved in root_strs or cur.name in ("manifests", "blobs", "snapshots", "hub"):
            return
        try:
            cur.rmdir()  # Only succeeds if completely empty
        except OSError:
            return
        cur = cur.parent


def _quarantine_targets(
    *,
    targets: list[str],
    item: CacheItem,
    run_dir: Path,
    item_index: int,
) -> list[dict[str, Any]]:
    entries_dir = run_dir / "entries" / f"{item_index:04d}"
    entries_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []

    for sub_idx, t_str in enumerate(targets):
        src = Path(t_str)
        if not os.path.lexists(src):
            continue
        st = os.lstat(src)
        dest_name = f"{sub_idx:02d}_{src.name}"
        dest = entries_dir / dest_name

        kind = "symlink" if stat.S_ISLNK(st.st_mode) else ("dir" if stat.S_ISDIR(st.st_mode) else "file")
        sha256_val: str | None = None
        link_target: str | None = None
        file_checksums: dict[str, str] = {}

        if kind == "symlink":
            link_target = os.readlink(src)
            os.symlink(link_target, dest)
            os.unlink(src)
        elif kind == "file":
            if st.st_size <= 256 * 1024 * 1024:
                sha256_val = compute_sha256(src)
            shutil.move(str(src), str(dest))
        else:
            # Record SHA-256 of regular files <= 64 MB inside quarantined directory for verified rollback
            for root_w, _dirs, files in os.walk(src, followlinks=False):
                for fname in files:
                    fpath = Path(root_w) / fname
                    try:
                        fst = os.lstat(fpath)
                        if stat.S_ISREG(fst.st_mode) and fst.st_size <= 64 * 1024 * 1024:
                            rel_key = str(fpath.relative_to(src))
                            digest = compute_sha256(fpath)
                            if digest:
                                file_checksums[rel_key] = digest
                    except OSError:
                        continue
            shutil.move(str(src), str(dest))

        records.append(
            {
                "ecosystem": item.ecosystem,
                "label": item.label,
                "original_path": str(src),
                "stored_rel_path": str(dest.relative_to(run_dir)),
                "entry_type": kind,
                "size_bytes": st.st_size,
                "mtime": st.st_mtime,
                "mode": stat.S_IMODE(st.st_mode),
                "sha256": sha256_val,
                "link_target": link_target,
                "dir_file_checksums": file_checksums,
            }
        )
    return records


def list_quarantine_runs(
    *,
    quarantine_dir: Path | None = None,
    env: dict[str, str] | None = None,
    home_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """List available quarantine snapshots sorted newest-first."""
    base = quarantine_dir if quarantine_dir is not None else resolve_quarantine_base(env=env, home_dir=home_dir)
    if not base.is_dir():
        return []
    runs: list[dict[str, Any]] = []
    for child in sorted(base.iterdir(), key=lambda p: p.name, reverse=True):
        mfile = child / "manifest.json"
        if not mfile.is_file():
            continue
        try:
            data = json.loads(mfile.read_text(encoding="utf-8"))
            runs.append(
                {
                    "run_id": data.get("run_id", child.name),
                    "created_at": data.get("created_at", ""),
                    "mode": data.get("mode", ""),
                    "entry_count": len(data.get("entries", [])),
                    "total_reclaimable_bytes": int(data.get("total_reclaimable_bytes", 0)),
                    "path": str(child),
                }
            )
        except (OSError, json.JSONDecodeError):
            continue
    return runs


def restore_quarantine_run(
    run_id_or_latest: str = "latest",
    *,
    quarantine_dir: Path | None = None,
    overwrite: bool = False,
    env: dict[str, str] | None = None,
    home_dir: Path | None = None,
) -> dict[str, Any]:
    """Verify SHA-256 checksums and atomically restore a quarantined cleanup snapshot."""
    base = quarantine_dir if quarantine_dir is not None else resolve_quarantine_base(env=env, home_dir=home_dir)
    runs = list_quarantine_runs(quarantine_dir=base, env=env, home_dir=home_dir)
    if not runs:
        raise FileNotFoundError(f"No quarantine snapshots found in {base}")

    if run_id_or_latest == "latest":
        chosen = runs[0]
    else:
        matches = [r for r in runs if r["run_id"] == run_id_or_latest]
        if not matches:
            raise FileNotFoundError(f"Quarantine snapshot {run_id_or_latest!r} not found in {base}")
        chosen = matches[0]

    run_dir = Path(chosen["path"])
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    entries: list[dict[str, Any]] = manifest.get("entries", [])

    # Pass 1: Pre-flight integrity & collision check BEFORE moving anything!
    for rec in entries:
        stored = run_dir / rec["stored_rel_path"]
        orig = Path(rec["original_path"])
        etype = rec["entry_type"]

        if not os.path.lexists(stored):
            raise FileNotFoundError(f"Quarantined payload missing: {stored}")
        if os.path.lexists(orig) and not overwrite:
            raise FileExistsError(
                f"Destination already exists (pass --overwrite to replace): {orig}"
            )
        if etype == "file" and rec.get("sha256"):
            actual = compute_sha256(stored)
            if actual != rec["sha256"]:
                raise ValueError(
                    f"SHA-256 integrity mismatch for {stored}: expected {rec['sha256']}, got {actual}"
                )
        elif etype == "dir" and rec.get("dir_file_checksums"):
            for rel_f, exp_sha in rec["dir_file_checksums"].items():
                f_check = stored / rel_f
                actual = compute_sha256(f_check)
                if actual != exp_sha:
                    raise ValueError(
                        f"SHA-256 integrity mismatch inside quarantined dir {f_check}: expected {exp_sha}, got {actual}"
                    )

    # Pass 2: Restore all items
    restored_paths: list[str] = []
    for rec in entries:
        stored = run_dir / rec["stored_rel_path"]
        orig = Path(rec["original_path"])
        orig.parent.mkdir(parents=True, exist_ok=True)
        if os.path.lexists(orig) and overwrite:
            if os.path.islink(orig) or os.path.isfile(orig):
                os.unlink(orig)
            else:
                shutil.rmtree(orig)

        etype = rec["entry_type"]
        if etype == "symlink":
            target = rec.get("link_target") or os.readlink(stored)
            os.symlink(target, orig)
            os.unlink(stored)
        else:
            shutil.move(str(stored), str(orig))
            mtime = float(rec.get("mtime", 0.0))
            if mtime > 0:
                try:
                    os.utime(orig, (mtime, mtime))
                except OSError:
                    pass
        restored_paths.append(str(orig))

    shutil.rmtree(run_dir, ignore_errors=True)
    return {
        "run_id": manifest["run_id"],
        "restored_count": len(restored_paths),
        "restored_paths": restored_paths,
        "restored_bytes": int(manifest.get("total_reclaimable_bytes", 0)),
    }
