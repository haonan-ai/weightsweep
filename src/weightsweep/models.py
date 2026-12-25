"""Core data models for weightsweep scanning, auditing, deduplication, and safe cleanup."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class CacheItem:
    """A discrete inspectable or reclaimable unit within a local cache ecosystem."""

    ecosystem: str
    item_id: str
    label: str
    path: str
    kind: str  # e.g. 'model', 'dataset', 'orphan_blob', 'partial', 'old_revision', 'pkg_archive', 'pkg_dir', 'temp_dir'
    safety: str  # 'safe' (zero-risk garbage/orphan), 'cache' (re-downloadable), 'caution' (shared/active/symlink)
    logical_bytes: int
    physical_bytes: int
    reclaimable_bytes: int
    file_count: int = 1
    mtime: float = 0.0
    atime: float = 0.0
    shared_hardlinks: int = 0
    active_lock_pids: list[int] = field(default_factory=list)
    model_family: str | None = None
    quantization: str | None = None
    content_hashes: dict[str, int] = field(default_factory=dict)  # sha256_hex -> byte_size
    notes: str = ""
    delete_targets: list[str] = field(default_factory=list)  # exact paths to remove/quarantine if different from `path`

    def effective_targets(self) -> list[str]:
        return self.delete_targets if self.delete_targets else [self.path]

    def last_used_epoch(self) -> float:
        return max(self.mtime, self.atime)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class AuditFinding:
    """A structured health, orphan, hardlink, lock, or budget issue discovered during audit."""

    severity: str  # 'error', 'warning', 'info'
    code: str  # e.g. 'OLLAMA_ORPHAN_BLOB', 'HF_INCOMPLETE_DOWNLOAD', 'UV_SYMLINK_MODE', 'CROSS_ECO_DUPLICATE'
    ecosystem: str
    title: str
    path: str
    reclaimable_bytes: int = 0
    recommendation: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DuplicateGroup:
    """Exact byte-identical or same-family model weights duplicated across ecosystems."""

    match_type: str  # 'exact_sha256' or 'family_overlap'
    key: str  # sha256 hex or normalized family slug
    ecosystems: list[str]
    occurrences: list[dict[str, Any]]
    total_bytes: int
    redundant_bytes: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class EcosystemSummary:
    """Aggregated disk metrics for a single cache ecosystem."""

    ecosystem: str
    display_name: str
    roots: list[str]
    exists: bool
    item_count: int = 0
    logical_bytes: int = 0
    physical_bytes: int = 0
    safe_reclaimable_bytes: int = 0
    total_reclaimable_bytes: int = 0
    shared_hardlink_bytes: int = 0
    locked_bytes: int = 0
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ScanReport:
    """Full result of a multi-ecosystem scan and audit pass."""

    generated_at: str
    duration_ms: float
    ecosystems: list[EcosystemSummary]
    items: list[CacheItem]
    findings: list[AuditFinding]
    duplicates: list[DuplicateGroup]
    total_logical_bytes: int
    total_physical_bytes: int
    total_safe_reclaimable_bytes: int
    total_reclaimable_bytes: int
    total_shared_hardlink_bytes: int
    warn_over_bytes: int | None = None
    over_budget: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CleanAction:
    """A planned or executed cleanup action on a single CacheItem."""

    ecosystem: str
    label: str
    kind: str
    safety: str
    targets: list[str]
    logical_bytes: int
    reclaimable_bytes: int
    status: str  # 'planned', 'deleted', 'quarantined', 'skipped_locked', 'skipped_kept', 'skipped_shared', 'error'
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CleanReport:
    """Summary of a dry-run or applied cleanup pass."""

    generated_at: str
    dry_run: bool
    mode: str
    quarantine_run_id: str | None
    quarantine_dir: str | None
    planned_actions: list[CleanAction]
    skipped_actions: list[CleanAction]
    total_reclaimable_bytes: int
    freed_physical_bytes: int
    remaining_physical_bytes: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
