# Changelog

All notable changes to `weightsweep` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-12-25

### Added
- **Cross-Ecosystem Semantic Adapters**:
  - **HuggingFace Hub & Xet (`hf`)**: Content-addressed snapshot-to-blob reference graph detecting `.incomplete` shards, unreferenced store-only orphan blobs, broken snapshot symlinks, superseded revisions with exclusive blob calculation, multi-quantization GGUF variants, and `xet` chunk/log caches.
  - **Ollama (`ollama`)**: Manifest-to-blob digest graph detecting unreferenced `sha256-*` orphan blobs, `*-partial` interrupted pulls, missing layers, shared base-layer protection across sibling tags, and corrupted-manifest safety downgrade.
  - **LM Studio (`lmstudio`)** and **PyTorch / TorchHub / Whisper / vLLM / ModelScope (`torch`)**: Model & checkpoint inventory with partial download detection and model family/quantization extraction.
  - **Conda / Mamba / Miniforge (`conda`)**: Leftover `.conda`/`.tar.bz2` archive detection, repodata cache inspection, and hardlink-aware separation of unlinked extracted packages (`st_nlink == 1`) vs active environment-linked packages (`st_nlink > 1`).
  - **`uv` & `pip` (`uv`, `pip`)** and **Dev Caches (`dev`)**: Orphaned stale `.tmp*` extraction directory cleanup, granular `archive-v0` hardlink accounting, and automatic `uv` `link-mode = "symlink"` environment breakage protection.
- **POSIX Hardlink-Aware Physical Byte Engine**: Deduplicates `(st_dev, st_ino, st_nlink)` so reported reclaimable bytes reflect true physical disk blocks freed rather than misleading `du` totals.
- **Cross-Ecosystem Duplicate Weight Detector**: Zero-I/O SHA-256 matching across HuggingFace LFS & Ollama blobs, size-gated hashing for regular `.gguf`/`.safetensors`/`.pt` files, and normalized model-family overlap detection.
- **Safe Reclaimer, Active Process Lock Guard & Reversible Quarantine**:
  - Strict dry-run preview by default (`--apply` required for mutations) and root-containment boundary checks.
  - Live `/proc/<pid>/fd` & `/proc/<pid>/maps` (plus `lsof` fallback) active open-model lock protection.
  - Persistent `~/.config/weightsweep/keep.toml` whitelist (`weightsweep keep list|add|remove`).
  - Deterministic Two-Stage LRU `--max-size` budget eviction and `--older-than` age filtering.
  - SHA-256 manifest `--quarantine` and atomic `weightsweep restore` rollback with tamper detection.
- **Offline HTML Audit Dashboard & Sandbox Demo**: Self-contained zero-CDN `--html` dashboard with strict CSP and XSS-safe inline JSON serialization, plus `weightsweep demo` sandbox generator.
