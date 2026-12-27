"""Cross-ecosystem duplicate model weight detection (exact SHA-256 & normalized family overlap)."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any

from weightsweep.models import CacheItem, DuplicateGroup

_WEIGHT_EXTENSIONS = (".gguf", ".safetensors", ".bin", ".pt", ".pth", ".onnx", ".ckpt")
_HEX64_CHARS = frozenset("0123456789abcdef")
_SAMPLE_BYTES = 1024 * 1024  # 1 MiB per sample window (head + middle + tail)


def is_hex64(value: str) -> bool:
    return len(value) == 64 and all(c in _HEX64_CHARS for c in value.lower())


def compute_sha256(file_path: Path, *, chunk_size: int = 1024 * 1024) -> str | None:
    """Stream-compute SHA-256 hex digest of a regular file."""
    h = hashlib.sha256()
    try:
        with open(file_path, "rb") as fh:
            while True:
                chunk = fh.read(chunk_size)
                if not chunk:
                    break
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return None


def compute_partial_fingerprint(file_path: Path, file_size: int, *, sample_bytes: int = _SAMPLE_BYTES) -> str | None:
    """Compute a fast (<2 ms) 3-point SHA-256 fingerprint (head + middle + tail) + byte size.

    Used to pre-filter size-colliding multi-GB unhashed weights before streaming full SHA-256,
    avoiding gigabytes of unnecessary disk I/O on coincidental same-size files.
    """
    h = hashlib.sha256()
    h.update(str(file_size).encode("ascii"))
    try:
        with open(file_path, "rb") as fh:
            if file_size <= sample_bytes * 3:
                h.update(fh.read())
                return h.hexdigest()
            # Head
            h.update(fh.read(sample_bytes))
            # Middle
            mid = max(0, (file_size // 2) - (sample_bytes // 2))
            fh.seek(mid)
            h.update(fh.read(sample_bytes))
            # Tail
            fh.seek(max(0, file_size - sample_bytes))
            h.update(fh.read(sample_bytes))
        return h.hexdigest()
    except OSError:
        return None


def _collect_unhashed_weight_files(item: CacheItem, *, min_bytes: int) -> list[tuple[Path, int]]:
    """Collect regular weight files under `item.path` when `item.content_hashes` isn't pre-populated."""
    if item.content_hashes:
        return []
    p = Path(item.path)
    out: list[tuple[Path, int]] = []
    try:
        if p.is_file() and not p.is_symlink():
            st = p.stat()
            if st.st_size >= min_bytes and p.name.lower().endswith(_WEIGHT_EXTENSIONS):
                out.append((p, st.st_size))
            return out
        if not p.is_dir() or p.is_symlink():
            return out
    except OSError:
        return out

    stack = [str(p)]
    while stack:
        cur = stack.pop()
        try:
            with os.scandir(cur) as it:
                for entry in it:
                    try:
                        if entry.is_symlink():
                            continue
                        if entry.is_dir(follow_symlinks=False):
                            stack.append(entry.path)
                        elif entry.is_file(follow_symlinks=False):
                            if entry.name.lower().endswith(_WEIGHT_EXTENSIONS):
                                est = entry.stat(follow_symlinks=False)
                                if est.st_size >= min_bytes:
                                    out.append((Path(entry.path), est.st_size))
                    except OSError:
                        continue
        except OSError:
            continue
    return out


def detect_cross_ecosystem_duplicates(
    items: list[CacheItem],
    *,
    min_weight_bytes: int = 64 * 1024,
    max_hash_file_bytes: int = 64 * 1024 * 1024 * 1024,
) -> list[DuplicateGroup]:
    """Detect duplicate weights stored across 2+ distinct ecosystems.

    Optimization:
    - Uses zero-I/O content hashes already embedded in HuggingFace LFS `blobs/<sha256>` and
      Ollama `blobs/sha256-<hex>` filenames.
    - For unhashed regular `.gguf`/`.safetensors`/`.pt`/`.ckpt` files (LM Studio, llama.cpp,
      ComfyUI, PyTorch), only inspects files whose exact `st_size` collides across >= 2 ecosystems.
    - When all candidates in a size bucket lack preknown SHA-256 hashes, filters them via a
      3-point partial fingerprint (head + middle + tail) before streaming full SHA-256, making
      dedup of 4 GB–64 GB checkpoints fast and accurate.
    """
    # Map byte_size -> list of (item, preknown_sha_or_None, file_path_or_None)
    by_size: dict[int, list[tuple[CacheItem, str | None, Path | None]]] = {}

    for item in items:
        if item.kind in ("partial", "temp_dir"):
            continue
        for sha, bsize in item.content_hashes.items():
            if bsize >= min_weight_bytes and is_hex64(sha):
                by_size.setdefault(bsize, []).append((item, sha.lower(), None))
        for fpath, bsize in _collect_unhashed_weight_files(item, min_bytes=min_weight_bytes):
            by_size.setdefault(bsize, []).append((item, None, fpath))

    # Hash only size-colliding (and partial-fingerprint-verified when all unhashed) files across >= 2 ecosystems
    by_sha: dict[str, list[tuple[CacheItem, int, str]]] = {}
    for bsize, entries in by_size.items():
        ecos = {e[0].ecosystem for e in entries}
        if len(ecos) < 2:
            continue

        has_preknown = any(e[1] is not None for e in entries)
        candidates = entries
        if not has_preknown:
            fp_buckets: dict[str, list[tuple[CacheItem, str | None, Path | None]]] = {}
            for item, sha, fpath in entries:
                if fpath is None:
                    continue
                fp = compute_partial_fingerprint(fpath, bsize)
                if fp is not None:
                    fp_buckets.setdefault(fp, []).append((item, sha, fpath))
            candidates = []
            for bucket in fp_buckets.values():
                if len({e[0].ecosystem for e in bucket}) >= 2:
                    candidates.extend(bucket)

        for item, sha, fpath in candidates:
            resolved_sha = sha
            loc = item.path
            if resolved_sha is None and fpath is not None and bsize <= max_hash_file_bytes:
                resolved_sha = compute_sha256(fpath)
                loc = str(fpath)
                if resolved_sha:
                    item.content_hashes[resolved_sha] = bsize
            if resolved_sha:
                by_sha.setdefault(resolved_sha, []).append((item, bsize, loc))

    groups: list[DuplicateGroup] = []
    exact_covered_families: set[str] = set()

    for sha, matches in by_sha.items():
        # Deduplicate multiple references inside the same (ecosystem, item_id)
        seen_items: set[tuple[str, str]] = set()
        occ: list[dict[str, Any]] = []
        ecos_list: list[str] = []
        unit_size = 0
        for item, bsize, loc in matches:
            key = (item.ecosystem, item.item_id)
            if key in seen_items:
                continue
            seen_items.add(key)
            unit_size = max(unit_size, bsize)
            if item.ecosystem not in ecos_list:
                ecos_list.append(item.ecosystem)
            if item.model_family:
                exact_covered_families.add(item.model_family)
            occ.append(
                {
                    "ecosystem": item.ecosystem,
                    "label": item.label,
                    "path": loc,
                    "bytes": bsize,
                    "quantization": item.quantization,
                }
            )
        if len(ecos_list) >= 2 and len(occ) >= 2:
            total = sum(int(o["bytes"]) for o in occ)
            groups.append(
                DuplicateGroup(
                    match_type="exact_sha256",
                    key=sha,
                    ecosystems=sorted(ecos_list),
                    occurrences=occ,
                    total_bytes=total,
                    redundant_bytes=max(0, total - unit_size),
                )
            )

    # Phase 2: Normalized model family overlap across >= 2 ecosystems
    by_family: dict[str, list[CacheItem]] = {}
    for item in items:
        if item.kind != "model" or not item.model_family or len(item.model_family) < 4:
            continue
        if item.model_family in exact_covered_families:
            continue
        by_family.setdefault(item.model_family, []).append(item)

    for fam, fam_items in by_family.items():
        ecos = sorted({it.ecosystem for it in fam_items})
        if len(ecos) < 2:
            continue
        occ = [
            {
                "ecosystem": it.ecosystem,
                "label": it.label,
                "path": it.path,
                "bytes": it.physical_bytes,
                "quantization": it.quantization,
            }
            for it in sorted(fam_items, key=lambda x: (-x.physical_bytes, x.ecosystem))
        ]
        total = sum(it.physical_bytes for it in fam_items)
        largest = max(it.physical_bytes for it in fam_items)
        groups.append(
            DuplicateGroup(
                match_type="family_overlap",
                key=fam,
                ecosystems=ecos,
                occurrences=occ,
                total_bytes=total,
                redundant_bytes=max(0, total - largest),
            )
        )

    groups.sort(key=lambda g: (0 if g.match_type == "exact_sha256" else 1, -g.redundant_bytes, g.key))
    return groups
