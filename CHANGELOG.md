# Changelog

All notable changes to `weightsweep` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.7.0] - 2026-12-31

### Added
- **Expanded Modern Dev & Build Caches (`--target dev`, aliases `rattler`, `pixi`, `turbo`, `pipx`, `jetbrains`)**: Added Pixi/Rattler (`RATTLER_CACHE_DIR` / `~/.cache/rattler`), Turborepo (`~/.cache/turbo`), `pipx` (`~/.cache/pipx`), and JetBrains IDE caches (`~/.cache/JetBrains`).

## [0.6.0] - 2026-12-30

### Added
- **Expanded ML & Desktop Dev Caches (`--target dev`, aliases `wandb`, `electron`, `cypress`, `node-gyp`, `mypy`)**: Added W&B artifact/temp caches (`WANDB_CACHE_DIR` / `~/.cache/wandb` and `WANDB_ARTIFACT_DIR` / `~/.local/share/wandb/artifacts`), Electron (`~/.cache/electron`, `~/.cache/electron-builder`), Cypress (`~/.cache/Cypress`), and `node-gyp` (`~/.cache/node-gyp`).

## [0.5.0] - 2026-12-29

### Added
- **Expanded Native Compiler & Build-System Caches (`--target dev`, aliases `ccache`, `sccache`, `pre-commit`, `bazel`, `zig`, `vcpkg`, `nuget`, `ruff`)**: Added `CCACHE_DIR` / `~/.cache/ccache`, `SCCACHE_DIR` / `~/.cache/sccache`, `PRE_COMMIT_HOME` / `~/.cache/pre-commit`, `ZIG_GLOBAL_CACHE_DIR` / `~/.cache/zig`, `~/.cache/bazel`, `~/.cache/vcpkg`, `~/.nuget/packages`, `~/.cache/ruff`, and `~/.cache/mypy`.

## [0.4.0] - 2026-12-28

### Added
- **Expanded GPU / Scientific JIT Kernel Caches (`--target torch`, aliases `cupy`, `numba`, `jax`)**: Added CuPy (`CUPY_CACHE_DIR` / `~/.cache/cupy`), Numba (`NUMBA_CACHE_DIR` / `~/.cache/numba`), PyTorch C++ extensions (`TORCH_EXTENSIONS_DIR` / `~/.cache/torch_extensions`), JAX compilation cache (`JAX_COMPILATION_CACHE_DIR` / `~/.cache/jax`), OpenAI CLIP (`~/.cache/clip`), and Sentence-Transformers (`~/.cache/sentence_transformers`).
- **Expanded Developer Toolchain Caches (`--target dev`, aliases `mise`, `deno`, `gradle`, `maven`, `poetry`, `pdm`, `rustup`)**: Added `mise` (`MISE_CACHE_DIR` / `~/.local/share/mise/downloads`), Deno (`DENO_DIR` / `~/.cache/deno`), Gradle (`~/.gradle/caches`), Maven (`~/.m2/repository`), Cargo Git DB (`~/.cargo/git/db`), Rustup downloads (`~/.rustup/downloads`), Poetry (`~/.cache/pypoetry`), and PDM (`~/.cache/pdm`).

## [0.3.0] - 2026-12-28

### Added
- **Expanded 2026 Dev Cache Coverage (`--target dev`, aliases `bun`, `pnpm`, `go`, `yarn`, `playwright`)**: Added Bun (`~/.bun/install/cache`, `BUN_INSTALL_CACHE_DIR`), pnpm store (`~/.local/share/pnpm/store`, `PNPM_STORE_DIR` — with automatic POSIX hardlink `st_nlink` accounting), Go build & module caches (`GOCACHE` / `GOMODCACHE`), Yarn (`~/.cache/yarn`), and Puppeteer (`~/.cache/puppeteer`).
- **Expanded AI/ML Weight Caches (`--target torch`, aliases `kagglehub`, `mlx`, `fastembed`)**: Added KaggleHub (`~/.cache/kagglehub`, `KAGGLEHUB_CACHE`), Apple MLX (`~/.cache/mlx`), FastEmbed (`~/.cache/fastembed`), and Chroma (`~/.cache/chroma`).
- **GitHub-Flavored Markdown Output (`weightsweep scan --markdown` / `--md`, `audit --md`)**: Clean, paste-ready Markdown storage summary tables for PRs, issues, and team ops reports.

## [0.2.0] - 2026-12-27

### Added
- **New `llamacpp` Adapter (`--target llamacpp` / `llama.cpp`)**: Discovers `LLAMA_CACHE`, `~/.cache/llama.cpp`, and macOS `~/Library/Caches/llama.cpp`, cleans interrupted `.downloadInProgress`/`.part`/`.tmp` downloads as `safe`, pairs `.etag` sidecars with parent `.gguf` weights, and detects cross-ecosystem duplicates against Ollama, LM Studio, and HuggingFace.
- **New `comfyui` Adapter (`--target comfyui` / `comfy`)**: Discovers `COMFYUI_MODEL_DIR`, `COMFYUI_PATH/models`, standard Linux/macOS ComfyUI model directories, and zero-dependency parsing of `extra_model_paths.yaml` (`checkpoints`, `diffusion_models`, `unet`, `loras`, `vae`, `controlnet`, `clip`, etc.) with cross-ecosystem duplicate weight detection.
- **Expanded GPU / LLM Kernel JIT Cache Coverage (`--target torch`)**: Added `SGLANG_CACHE_DIR` (`~/.cache/sglang`), `VLLM_ASSETS_CACHE` (`~/.cache/vllm`), `TRITON_CACHE_DIR` (`~/.triton/cache`), `TORCHINDUCTOR_CACHE_DIR` (`/tmp/torchinductor_<user>`), and `CUDA_CACHE_PATH` (`~/.nv/ComputeCache`), cleanly grouped as `jit_cache` items.
- **Human-Readable `uv` Wheel Cache Labels**: Resolves opaque `uv/archive-v0/<hash>` directories via O(1) `*.dist-info` inspection (e.g., `uv/archive-v0/wJpi4qlR63m6ZMIz (torch==2.10.0+cu128)`), enabling intuitive inspection and `weightsweep keep add "torch*"` whitelisting.
- **Fast 3-Point Partial Fingerprint for 4 GB–64 GB Duplicate Weights**: Raised cross-ecosystem unhashed weight dedup ceiling from 4 GiB to 64 GiB using a `<2 ms` head/middle/tail partial fingerprint pre-filter before full SHA-256 verification.

### Fixed
- **Modern Conda / Mamba 2.x Nested Channel Cache (`pkgs/https/...` & `pkgs/http/...`)**: Recursively traverses channel/mirror URL trees (including deep mirror paths such as `pkgs/https/<mirror>/.../conda-forge/linux-64/`) so nested `.conda`/`.tar.bz2` leftover tarballs and extracted package hardlinks receive individual `safe` and `st_nlink` accounting.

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
