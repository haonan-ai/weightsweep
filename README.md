# weightsweep

**English** | [简体中文](README_ZH.md)

[![CI](https://github.com/haonan-ai/weightsweep/actions/workflows/ci.yml/badge.svg)](https://github.com/haonan-ai/weightsweep/actions/workflows/ci.yml)
[![Release](https://github.com/haonan-ai/weightsweep/actions/workflows/release.yml/badge.svg)](https://github.com/haonan-ai/weightsweep/releases)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776ab.svg)](https://www.python.org)

**Zero-dependency, cross-ecosystem local AI/ML model & developer cache auditor, hardlink-aware physical space calculator, and safe reclaimer CLI.**

`weightsweep` covers **two clean storage pillars across 30+ ecosystems** on **Linux desktops, headless SSH workstations, macOS, and Windows**:
- **AI/ML Weights & Runtime Caches**: HuggingFace Hub & Xet, Ollama, LM Studio, llama.cpp, ComfyUI, PyTorch / vLLM / SGLang / Triton / CUDA JIT / CuPy / Numba / JAX / KaggleHub / MLX.
- **Full-Stack Developer & Build Caches**: Conda / Mamba, `uv`, `pip`, Poetry, npm / pnpm / Bun / Deno, Go, Cargo, `mise`, Gradle / Maven, Playwright, and more.

It reveals orphaned content-addressed blobs, interrupted shards, cross-ecosystem duplicate weights (up to 64 GB), and the **true physical disk bytes** you will actually get back (with `--markdown`, `--json`, and strict-CSP `--html` reports).

---

## Why `weightsweep`?

Anyone running local LLMs or ML training quickly loses **50–500 GB** across hidden directories—and standard cleanup tools either break live environments or lie about disk savings:

1. **Orphaned content-addressed blobs accumulate silently**:
   - **Ollama** leaves multi-gigabyte unreferenced blobs behind in `~/.ollama/models/blobs/` when manifests change or pulls fail ([ollama#18595](https://github.com/ollama/ollama/issues/18595)).
   - **HuggingFace Hub** leaves `.incomplete` shards, dangling snapshot symlinks, superseded revisions, and store-only orphan blobs invisible to `cache ls` ([huggingface_hub#5145](https://github.com/huggingface/huggingface_hub/issues/5145)).
2. **Naive cleaners report fake "hardlink savings" (or break `uv` symlinked venvs)**:
   - Modern package tools (`uv` in `~/.cache/uv/archive-v0` and Conda/Miniforge in `~/miniforge3/pkgs`) **hardlink (`st_nlink > 1`)** cached files into your active `.venv` and `conda/envs/*` directories. Deleting a hardlinked cache entry unlinks only one reference—**freeing `0 B` on `df -h`**. Worse, if `uv` runs with `link-mode = "symlink"`, deleting `~/.cache/uv` breaks active virtualenvs immediately.
   - `weightsweep` deduplicates POSIX `(st_dev, st_ino, st_nlink)` across every scanned file to separate **True Physical Reclaimable Bytes** from **Hardlink-Shared Bytes**, and automatically guards `uv` symlink-mode caches.
3. **Cross-ecosystem duplicate weights**:
   - Detects identical **SHA-256 weight blobs** (zero-I/O digest matching across HuggingFace LFS & Ollama, plus size-gated hashing for LM Studio / PyTorch) and same-family multi-quantization overlaps (`Q4_K_M` vs `Q8_0` vs `FP16`).
4. **Built for headless SSH GPU servers & safe rollback**:
   - Pure Python 3.10+ standard library (**zero runtime dependencies**), strict **Dry-Run by default**, live `/proc` open-FD & `mmap` lock detection (never deletes weights currently loaded by a running inference/training PID), persistent `keep.toml` whitelist, `--max-size` LRU budget pruning, and SHA-256 verified `--quarantine` / `weightsweep restore`.

---

## QuickStart (<= 3 Commands)

### Option A — Instant Run via `uvx` / `pip`

```bash
# 1. Try the zero-touch sandbox demo (does not touch your home directory)
uvx weightsweep demo --dir ./ws-demo --html ./ws-demo/report.html

# 2. Read-only scan & deep orphan/duplicate audit on your machine
uvx weightsweep audit --html ./storage-audit.html

# 3. Preview zero-risk cleanup (dry-run default), then apply with reversible quarantine
uvx weightsweep clean --safe-only
uvx weightsweep clean --safe-only --quarantine --apply
```

### Option B — Standalone Single-File Executable (`weightsweep.pyz`, ~46 KB, Air-Gapped Server Ready)

```bash
curl -fsSLO https://github.com/haonan-ai/weightsweep/releases/latest/download/weightsweep.pyz
python3 weightsweep.pyz audit
```

---

## Real Terminal Output

```text
$ weightsweep demo --dir /tmp/ws-demo
weightsweep v0.1.0 — Cross-Ecosystem AI/ML & Dev Storage Summary (1.6 ms)

ECOSYSTEM                             ITEMS     LOGICAL    PHYSICAL   HL-SHARED  SAFE-CLEAN   MAX-CLEAN
-------------------------------------------------------------------------------------------------------
HuggingFace Hub & Xet                     5      1.7 MB      1.7 MB         0 B    540.1 KB      1.7 MB
Ollama Model Store                        3    954.6 KB    954.6 KB         0 B    442.1 KB    954.6 KB
Conda / Mamba Packages                    3    601.6 KB    601.6 KB    253.9 KB    152.3 KB    347.7 KB
LM Studio Models                          2    587.2 KB    587.2 KB         0 B     75.2 KB    587.2 KB
uv Python Cache                           2    199.2 KB    199.2 KB         0 B     93.8 KB    199.2 KB
-------------------------------------------------------------------------------------------------------
TOTAL (POSIX Inode Deduplicated)         15      3.9 MB      3.9 MB    253.9 KB      1.3 MB      3.7 MB

Health & Orphan Audit Findings (12):
  [WARNING] OLLAMA_ORPHAN_BLOB: Orphaned Ollama blob sha256-5ac71b439164c3d5... (360.0 KB)
  [WARNING] HF_ORPHAN_BLOB: Orphan unreferenced blob in Qwen/Qwen2.5-7B-Instruct-GGUF (220.0 KB)
  [WARNING] HF_INCOMPLETE_BLOB: Incomplete download shard in Qwen/Qwen2.5-7B-Instruct-GGUF (128.0 KB)
  [WARNING] UV_ORPHAN_TMP_DIR: 1 orphaned `.tmp*` directory(ies) in uv cache (93.8 KB zero-risk reclaimable)
  [WARNING] OLLAMA_PARTIAL_BLOB: Interrupted Ollama download shard sha256-dddd... (82.0 KB)
  [INFO   ] CROSS_ECO_DUPLICATE: Byte-identical SHA-256 weight duplicated across [hf + lmstudio + ollama] (1.0 MB redundant)
  [INFO   ] HF_MULTI_QUANT_VARIANTS: Multiple quantization variants cached in Qwen/Qwen2.5-7B-Instruct-GGUF (Q4_K_M, Q8_0)
```

---

## Core Commands & Workflows

| Command | Purpose |
| :--- | :--- |
| `weightsweep scan [--target hf,ollama,...] [--markdown] [--json] [--html report.html]` | Fast cross-ecosystem inventory showing Logical, True Physical, Hardlink-Shared, and Safe/Max Reclaimable sizes. |
| `weightsweep audit [--warn-over 200G] [--fail-on-findings]` | Deep semantic audit for orphan blobs, partial shards, broken links, cross-tool duplicates, and CI/cron disk budget alerts (exits `2` when exceeded). |
| `weightsweep clean [--safe-only]` | **Dry-run preview** of zero-risk garbage (orphan blobs, `.incomplete`, `*-partial`, broken symlinks, superseded HF revisions, orphaned `uv/.tmp*`, leftover Conda `.conda`/`.tar.bz2` tarballs). |
| `weightsweep clean --max-size 80G --keep "llama3.1*" --apply` | Deterministic **Two-Stage LRU budget eviction** (cleans `safe` garbage first, then oldest unused `cache` items until physical footprint `<= 80 GiB`), skipping locked PIDs and whitelisted models. |
| `weightsweep clean --older-than 30d --quarantine --apply` | Moves stale items into a SHA-256 manifest quarantine instead of permanent deletion. |
| `weightsweep restore [latest\|RUN_ID] [--list]` | Verifies SHA-256 checksums of every quarantined file and atomically restores them to their original paths and timestamps. |
| `weightsweep keep {list,add,remove} [PATTERN]` | Manages persistent model/path protection rules in `~/.config/weightsweep/keep.toml`. |

### Multi-Disk GPU Servers & Environment Variables

`weightsweep` automatically honors `HF_HOME`, `HUGGINGFACE_HUB_CACHE`, `OLLAMA_MODELS`, `LM_STUDIO_MODELS_DIR`, `LLAMA_CACHE`, `COMFYUI_MODEL_DIR`, `COMFYUI_PATH` (including `extra_model_paths.yaml`), `TORCH_HOME`, `VLLM_ASSETS_CACHE`, `SGLANG_CACHE_DIR`, `TRITON_CACHE_DIR`, `TORCHINDUCTOR_CACHE_DIR`, `CUDA_CACHE_PATH`, `CONDA_PKGS_DIRS`, `UV_CACHE_DIR`, `PIP_CACHE_DIR`, and `UV_LINK_MODE`. For multi-disk setups, pass `--root /mnt/disk0 --root /mnt/disk1`.

---

## Comparison with Existing Tools

| Capability | `weightsweep` | `Jharu` (Tauri GUI) | `cache-commander` (`ccmd`) | `hf cache prune` | `kondo` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Linux & Headless SSH GPU Server CLI** | **Yes** | No (macOS/Win GUI) | TUI only | Yes (HF only) | Yes |
| **Zero Runtime Dependencies (`python3` stdlib)** | **Yes (`.pyz` ~46 KB)** | No | Rust binary | Requires `huggingface_hub` | Rust binary |
| **Ollama Manifest-vs-Blob Orphan Graph** | **Yes** | Basic folder view | No | No | No |
| **HuggingFace Orphans, `.incomplete` & Old Revs** | **Yes (+ Xet cache)** | Partial | Basic directory tree | Partial | No |
| **Conda / Mamba `pkgs/` Tarball & Hardlink Audit** | **Yes** | No | No | No | No |
| **True Physical Hardlink Accounting (`st_nlink`)** | **Yes** | No | No | No | No |
| **`uv` `link-mode = symlink` Breakage Protection** | **Yes** | No | No | N/A | N/A |
| **Cross-Ecosystem SHA-256 Duplicate Weight Detection** | **Yes** | No | No | No | No |
| **Live Process Open-FD / `mmap` Lock Guard** | **Yes** | No | No | No | No |
| **Non-Interactive `--max-size` LRU + SHA-256 `restore`** | **Yes** | No | No | No | No |

---

## Real Workstation Benchmark

Measured on an Ubuntu 24.04 x86_64 workstation (RTX 5060 Ti, NVMe SSD, Python 3.14):

1. **Live Production Workstation Read-Only Audit (`52.1 GB` / `518,433` files / `503,138` unique POSIX inodes across `uv`, `conda`, `pip`, `torch`, `hf`, `dev`)**:
   - **Wall-clock scan + `/proc` lock detection + inode deduplication**: **`2.05 s`** (`266 MB` peak RSS).
   - **Hardlink truth uncovered**: Out of `52.1 GB` physical cache (`27.2 GB` `uv` + `20.5 GB` `conda` + `4.0 GB` `pip`), **`27.7 GB` was actively hardlinked into live `.venv` and Conda environments (`0 B` freed if deleted)**, `24.5 GB` was genuinely physically reclaimable, and **`1.5 GB` was immediate zero-risk waste** (`147` leftover `.conda` archives + `8` abandoned `uv/.tmp*` directories + repodata cache).
2. **Isolated `522.3 MB` / `611`-file Multi-Ecosystem Mutation & Rollback Benchmark**:
   - Full `scan` + cross-ecosystem SHA-256 duplicate detection: **`2.7 ms`**
   - Self-contained offline HTML dashboard generation (`44.9 KB`, strict CSP): **`0.3 ms`**
   - `--safe-only --quarantine --apply` (`240.0 MB` moved + SHA-256 hashed): **`103.5 ms`**
   - `weightsweep restore latest` (SHA-256 verified byte-identical rollback): **`100.6 ms`**
   - `--max-size 200M --apply` Two-Stage LRU eviction (`362.3 MB` freed -> `160.0 MB` exact post-scan footprint): **`16.2 ms`**

---

## License

Released under the [MIT License](LICENSE).
