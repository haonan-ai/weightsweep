"""Pluggable ecosystem cache adapters for HuggingFace, Ollama, LM Studio,
PyTorch/Whisper/vLLM/ModelScope, Conda/Mamba, uv/pip, and developer package caches.
"""

from __future__ import annotations

import getpass
import json
import os
import re
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

from weightsweep.duplicates import is_hex64
from weightsweep.fs_safety import (
    TreeMetrics,
    compute_aggregate_inode_totals,
    detect_uv_symlink_mode,
    find_locking_pids_for_inodes,
    measure_path,
)
from weightsweep.models import AuditFinding, CacheItem, EcosystemSummary
from weightsweep.units import extract_quantization, format_size, normalize_model_family

ALL_TARGETS: tuple[str, ...] = (
    "hf",
    "ollama",
    "lmstudio",
    "llamacpp",
    "comfyui",
    "torch",
    "conda",
    "uv",
    "pip",
    "dev",
)

ECOSYSTEM_DISPLAY_NAMES: dict[str, str] = {
    "hf": "HuggingFace Hub & Xet",
    "ollama": "Ollama Model Store",
    "lmstudio": "LM Studio Models",
    "llamacpp": "llama.cpp Model Cache",
    "comfyui": "ComfyUI Models",
    "torch": "PyTorch / vLLM / SGLang / MLX / CuPy / JAX JIT",
    "conda": "Conda / Mamba Packages",
    "uv": "uv Python Cache",
    "pip": "pip Wheel & HTTP Cache",
    "dev": "Dev Caches (npm / pnpm / Bun / Deno / Go / Cargo / mise / Gradle / Maven)",
}

_COMFYUI_MODEL_SUBDIRS: frozenset[str] = frozenset(
    {
        "checkpoints",
        "diffusion_models",
        "unet",
        "loras",
        "vae",
        "controlnet",
        "clip",
        "clip_vision",
        "text_encoders",
        "embeddings",
        "upscale_models",
        "style_models",
        "ipadapter",
        "animatediff_models",
    }
)
_JIT_CACHE_ROOT_NAMES: frozenset[str] = frozenset(
    {"vllm", "sglang", "flashinfer", "ComputeCache", "cache", "cupy", "numba", "torch_extensions", "jax"}
)


@dataclass
class AdapterScanResult:
    summary: EcosystemSummary
    items: list[CacheItem] = field(default_factory=list)
    findings: list[AuditFinding] = field(default_factory=list)
    item_inodes: dict[str, dict[tuple[int, int], tuple[int, int, int]]] = field(default_factory=dict)


def parse_targets(raw: str | None) -> list[str]:
    """Parse comma-separated `--target` filter (e.g. 'hf,ollama,conda') with helpful aliases."""
    if not raw or raw.strip().lower() == "all":
        return list(ALL_TARGETS)
    alias_map = {
        "hf": "hf",
        "huggingface": "hf",
        "ollama": "ollama",
        "lms": "lmstudio",
        "lmstudio": "lmstudio",
        "lm-studio": "lmstudio",
        "llamacpp": "llamacpp",
        "llama.cpp": "llamacpp",
        "llama": "llamacpp",
        "comfyui": "comfyui",
        "comfy": "comfyui",
        "torch": "torch",
        "pytorch": "torch",
        "whisper": "torch",
        "vllm": "torch",
        "sglang": "torch",
        "triton": "torch",
        "cuda": "torch",
        "jit": "torch",
        "kagglehub": "torch",
        "mlx": "torch",
        "fastembed": "torch",
        "cupy": "torch",
        "numba": "torch",
        "jax": "torch",
        "conda": "conda",
        "mamba": "conda",
        "miniforge": "conda",
        "uv": "uv",
        "pip": "pip",
        "dev": "dev",
        "npm": "dev",
        "pnpm": "dev",
        "bun": "dev",
        "deno": "dev",
        "yarn": "dev",
        "go": "dev",
        "cargo": "dev",
        "rustup": "dev",
        "mise": "dev",
        "gradle": "dev",
        "maven": "dev",
        "poetry": "dev",
        "pdm": "dev",
        "playwright": "dev",
        "ccache": "dev",
        "sccache": "dev",
        "pre-commit": "dev",
        "precommit": "dev",
        "bazel": "dev",
        "zig": "dev",
        "vcpkg": "dev",
        "nuget": "dev",
        "ruff": "dev",
        "mypy": "dev",
        "wandb": "dev",
        "electron": "dev",
        "cypress": "dev",
        "node-gyp": "dev",
        "rattler": "dev",
        "pixi": "dev",
        "turbo": "dev",
        "pipx": "dev",
        "jetbrains": "dev",
    }
    chosen: list[str] = []
    for part in raw.split(","):
        tok = part.strip().lower()
        if not tok:
            continue
        mapped = alias_map.get(tok)
        if mapped is None:
            valid = ", ".join(ALL_TARGETS)
            raise ValueError(f"Unknown ecosystem target {part!r}. Valid targets: {valid}")
        if mapped not in chosen:
            chosen.append(mapped)
    return chosen or list(ALL_TARGETS)


def _dedup_existing_or_candidate_paths(candidates: list[Path]) -> list[Path]:
    seen: set[str] = set()
    out: list[Path] = []
    for p in candidates:
        expanded = p.expanduser()
        key = os.path.normpath(str(expanded))
        if key not in seen:
            seen.add(key)
            out.append(expanded)
    return out


def discover_ecosystem_roots(
    target: str,
    *,
    custom_roots: list[Path] | None = None,
    env: dict[str, str] | None = None,
    home_dir: Path | None = None,
) -> list[Path]:
    """Resolve candidate cache directories for `target`, honoring `--root` or standard env vars."""
    environ = os.environ if env is None else env
    if custom_roots:
        cands: list[Path] = []
        for base in custom_roots:
            b = base.expanduser()
            if target == "hf":
                cands.extend([b / ".cache" / "huggingface", b / "huggingface"])
                if b.name == "huggingface" or (b / "hub").is_dir():
                    cands.append(b)
            elif target == "ollama":
                cands.extend([b / ".ollama" / "models", b / "ollama" / "models", b / "ollama"])
                if (b / "manifests").is_dir() and (b / "blobs").is_dir():
                    cands.append(b)
            elif target == "lmstudio":
                cands.extend(
                    [
                        b / ".lmstudio" / "models",
                        b / ".cache" / "lm-studio" / "models",
                        b / "lmstudio" / "models",
                    ]
                )
            elif target == "llamacpp":
                cands.extend(
                    [
                        b / ".cache" / "llama.cpp",
                        b / "llama.cpp",
                        b / "Library" / "Caches" / "llama.cpp",
                    ]
                )
            elif target == "comfyui":
                cands.extend(
                    [
                        b / "ComfyUI" / "models",
                        b / "comfyui" / "models",
                        b / ".config" / "ComfyUI" / "models",
                        b / "Library" / "Application Support" / "ComfyUI" / "models",
                    ]
                )
                for yaml_candidate in (
                    b / "ComfyUI" / "extra_model_paths.yaml",
                    b / "comfyui" / "extra_model_paths.yaml",
                    b / "extra_model_paths.yaml",
                ):
                    cands.extend(_parse_comfyui_extra_model_paths(yaml_candidate))
                if (b / "models").is_dir() and _looks_like_comfyui_models_dir(b / "models"):
                    cands.append(b / "models")
                if _looks_like_comfyui_models_dir(b):
                    cands.append(b)
            elif target == "torch":
                cands.extend(
                    [
                        b / ".cache" / "torch",
                        b / "torch",
                        b / ".cache" / "whisper",
                        b / "whisper",
                        b / ".cache" / "vllm",
                        b / "vllm",
                        b / ".cache" / "sglang",
                        b / "sglang",
                        b / ".cache" / "modelscope",
                        b / "modelscope",
                        b / ".cache" / "kagglehub",
                        b / ".cache" / "mlx",
                        b / ".cache" / "fastembed",
                        b / ".cache" / "chroma",
                        b / ".cache" / "flashinfer",
                        b / ".cache" / "cupy",
                        b / ".cache" / "numba",
                        b / ".cache" / "torch_extensions",
                        b / ".cache" / "jax",
                        b / ".cache" / "clip",
                        b / ".cache" / "sentence_transformers",
                        b / ".triton" / "cache",
                        b / ".nv" / "ComputeCache",
                    ]
                )
            elif target == "conda":
                cands.extend(
                    [
                        b / "miniforge3" / "pkgs",
                        b / "mambaforge" / "pkgs",
                        b / "miniconda3" / "pkgs",
                        b / "anaconda3" / "pkgs",
                        b / ".conda" / "pkgs",
                        b / "conda" / "pkgs",
                        b / ".cache" / "conda",
                    ]
                )
                if b.name == "pkgs":
                    cands.append(b)
            elif target == "uv":
                cands.extend([b / ".cache" / "uv", b / "uv"])
                if (b / "archive-v0").is_dir():
                    cands.append(b)
            elif target == "pip":
                cands.extend([b / ".cache" / "pip", b / "pip"])
            elif target == "dev":
                cands.extend(
                    [
                        b / ".npm" / "_cacache",
                        b / ".npm",
                        b / ".bun" / "install" / "cache",
                        b / ".local" / "share" / "pnpm" / "store",
                        b / "Library" / "pnpm" / "store",
                        b / ".cache" / "yarn",
                        b / ".cache" / "go-build",
                        b / "go" / "pkg" / "mod" / "cache",
                        b / ".cargo" / "registry" / "cache",
                        b / ".cargo" / "git" / "db",
                        b / ".rustup" / "downloads",
                        b / ".cache" / "mise",
                        b / ".local" / "share" / "mise" / "downloads",
                        b / ".cache" / "deno",
                        b / ".gradle" / "caches",
                        b / ".m2" / "repository",
                        b / ".cache" / "pypoetry",
                        b / ".cache" / "pdm",
                        b / ".cache" / "ms-playwright",
                        b / ".cache" / "ccache",
                        b / ".cache" / "sccache",
                        b / ".cache" / "pre-commit",
                        b / ".cache" / "zig",
                        b / ".cache" / "bazel",
                        b / ".cache" / "vcpkg",
                        b / ".nuget" / "packages",
                        b / ".cache" / "ruff",
                        b / ".cache" / "mypy",
                        b / ".cache" / "puppeteer",
                        b / ".cache" / "wandb",
                        b / ".local" / "share" / "wandb" / "artifacts",
                        b / ".cache" / "electron",
                        b / ".cache" / "electron-builder",
                        b / ".cache" / "Cypress",
                        b / ".cache" / "node-gyp",
                        b / ".cache" / "rattler",
                        b / ".cache" / "turbo",
                        b / ".cache" / "pipx",
                        b / ".cache" / "JetBrains",
                    ]
                )
        deduped = _dedup_existing_or_candidate_paths(cands)
        existing = [p for p in deduped if p.exists()]
        # Prune nested duplicates (e.g. `.npm` vs `.npm/_cacache`)
        return _prune_nested_paths(existing)

    home = Path.home() if home_dir is None else home_dir
    xdg_cache = Path(environ.get("XDG_CACHE_HOME") or (home / ".cache")).expanduser()

    if target == "hf":
        cands = []
        if environ.get("HUGGINGFACE_HUB_CACHE"):
            hub_override = Path(environ["HUGGINGFACE_HUB_CACHE"]).expanduser()
            cands.append(hub_override.parent if hub_override.name == "hub" else hub_override)
        elif environ.get("HF_HUB_CACHE"):
            hub_override = Path(environ["HF_HUB_CACHE"]).expanduser()
            cands.append(hub_override.parent if hub_override.name == "hub" else hub_override)
        elif environ.get("HF_HOME"):
            cands.append(Path(environ["HF_HOME"]).expanduser())
        else:
            cands.append(xdg_cache / "huggingface")
        return _prune_nested_paths([p for p in _dedup_existing_or_candidate_paths(cands) if p.exists()])

    if target == "ollama":
        cands = []
        if environ.get("OLLAMA_MODELS"):
            cands.append(Path(environ["OLLAMA_MODELS"]).expanduser())
        else:
            cands.append(home / ".ollama" / "models")
            sys_ollama = Path("/usr/share/ollama/.ollama/models")
            if sys_ollama.exists() and os.access(sys_ollama, os.R_OK):
                cands.append(sys_ollama)
        return _prune_nested_paths([p for p in _dedup_existing_or_candidate_paths(cands) if p.exists()])

    if target == "lmstudio":
        cands = []
        if environ.get("LM_STUDIO_MODELS_DIR"):
            cands.append(Path(environ["LM_STUDIO_MODELS_DIR"]).expanduser())
        cands.extend([home / ".lmstudio" / "models", xdg_cache / "lm-studio" / "models"])
        return _prune_nested_paths([p for p in _dedup_existing_or_candidate_paths(cands) if p.exists()])

    if target == "llamacpp":
        cands = []
        if environ.get("LLAMA_CACHE"):
            cands.append(Path(environ["LLAMA_CACHE"]).expanduser())
        else:
            cands.extend([xdg_cache / "llama.cpp", home / "Library" / "Caches" / "llama.cpp"])
        return _prune_nested_paths([p for p in _dedup_existing_or_candidate_paths(cands) if p.exists()])

    if target == "comfyui":
        cands = []
        if environ.get("COMFYUI_MODEL_DIR"):
            cands.append(Path(environ["COMFYUI_MODEL_DIR"]).expanduser())
        if environ.get("COMFYUI_PATH"):
            cp = Path(environ["COMFYUI_PATH"]).expanduser()
            cands.append(cp / "models")
            cands.extend(_parse_comfyui_extra_model_paths(cp / "extra_model_paths.yaml"))
        default_comfy_bases = [
            home / "ComfyUI",
            home / "comfyui",
            home / ".config" / "ComfyUI",
            home / "Library" / "Application Support" / "ComfyUI",
        ]
        for cb in default_comfy_bases:
            cands.append(cb / "models")
            cands.extend(_parse_comfyui_extra_model_paths(cb / "extra_model_paths.yaml"))
        return _prune_nested_paths([p for p in _dedup_existing_or_candidate_paths(cands) if p.exists()])

    if target == "torch":
        cands = []
        if environ.get("TORCH_HOME"):
            cands.append(Path(environ["TORCH_HOME"]).expanduser())
        else:
            cands.append(xdg_cache / "torch")
        if environ.get("VLLM_ASSETS_CACHE"):
            cands.append(Path(environ["VLLM_ASSETS_CACHE"]).expanduser())
        else:
            cands.append(xdg_cache / "vllm")
        if environ.get("SGLANG_CACHE_DIR"):
            cands.append(Path(environ["SGLANG_CACHE_DIR"]).expanduser())
        else:
            cands.append(xdg_cache / "sglang")
        if environ.get("TRITON_CACHE_DIR"):
            cands.append(Path(environ["TRITON_CACHE_DIR"]).expanduser())
        else:
            cands.append(home / ".triton" / "cache")
        if environ.get("CUDA_CACHE_PATH"):
            cands.append(Path(environ["CUDA_CACHE_PATH"]).expanduser())
        else:
            cands.append(home / ".nv" / "ComputeCache")
        if environ.get("TORCHINDUCTOR_CACHE_DIR"):
            cands.append(Path(environ["TORCHINDUCTOR_CACHE_DIR"]).expanduser())
        elif home_dir is None:
            inductor_tmp = _default_torchinductor_tmp_dir()
            if inductor_tmp is not None:
                cands.append(inductor_tmp)
        if environ.get("KAGGLEHUB_CACHE"):
            cands.append(Path(environ["KAGGLEHUB_CACHE"]).expanduser())
        else:
            cands.append(xdg_cache / "kagglehub")
        if environ.get("CUPY_CACHE_DIR"):
            cands.append(Path(environ["CUPY_CACHE_DIR"]).expanduser())
        else:
            cands.append(xdg_cache / "cupy")
        if environ.get("NUMBA_CACHE_DIR"):
            cands.append(Path(environ["NUMBA_CACHE_DIR"]).expanduser())
        else:
            cands.append(xdg_cache / "numba")
        if environ.get("TORCH_EXTENSIONS_DIR"):
            cands.append(Path(environ["TORCH_EXTENSIONS_DIR"]).expanduser())
        else:
            cands.append(xdg_cache / "torch_extensions")
        if environ.get("JAX_COMPILATION_CACHE_DIR"):
            cands.append(Path(environ["JAX_COMPILATION_CACHE_DIR"]).expanduser())
        else:
            cands.append(xdg_cache / "jax")
        cands.extend(
            [
                xdg_cache / "whisper",
                xdg_cache / "modelscope",
                xdg_cache / "mlx",
                xdg_cache / "fastembed",
                xdg_cache / "chroma",
                xdg_cache / "flashinfer",
                xdg_cache / "clip",
                xdg_cache / "sentence_transformers",
            ]
        )
        return _prune_nested_paths([p for p in _dedup_existing_or_candidate_paths(cands) if p.exists()])

    if target == "conda":
        cands = []
        if environ.get("CONDA_PKGS_DIRS"):
            for part in environ["CONDA_PKGS_DIRS"].split(os.pathsep):
                if part.strip():
                    cands.append(Path(part.strip()).expanduser())
        cands.extend(
            [
                home / "miniforge3" / "pkgs",
                home / "mambaforge" / "pkgs",
                home / "miniconda3" / "pkgs",
                home / "anaconda3" / "pkgs",
                home / ".conda" / "pkgs",
                xdg_cache / "conda",
            ]
        )
        return _prune_nested_paths([p for p in _dedup_existing_or_candidate_paths(cands) if p.exists()])

    if target == "uv":
        cands = []
        if environ.get("UV_CACHE_DIR"):
            cands.append(Path(environ["UV_CACHE_DIR"]).expanduser())
        else:
            cands.extend([xdg_cache / "uv", home / "Library" / "Caches" / "uv"])
        return _prune_nested_paths([p for p in _dedup_existing_or_candidate_paths(cands) if p.exists()])

    if target == "pip":
        cands = []
        if environ.get("PIP_CACHE_DIR"):
            cands.append(Path(environ["PIP_CACHE_DIR"]).expanduser())
        else:
            cands.extend([xdg_cache / "pip", home / "Library" / "Caches" / "pip"])
        return _prune_nested_paths([p for p in _dedup_existing_or_candidate_paths(cands) if p.exists()])

    if target == "dev":
        cands = [
            home / ".npm" / "_cacache",
            Path(environ["BUN_INSTALL_CACHE_DIR"]).expanduser()
            if environ.get("BUN_INSTALL_CACHE_DIR")
            else (home / ".bun" / "install" / "cache"),
            Path(environ["PNPM_STORE_DIR"]).expanduser()
            if environ.get("PNPM_STORE_DIR")
            else (home / ".local" / "share" / "pnpm" / "store"),
            home / "Library" / "pnpm" / "store",
            xdg_cache / "yarn",
            Path(environ["GOCACHE"]).expanduser() if environ.get("GOCACHE") else (xdg_cache / "go-build"),
            (Path(environ["GOMODCACHE"]).expanduser() / "cache")
            if environ.get("GOMODCACHE")
            else (home / "go" / "pkg" / "mod" / "cache"),
            home / ".cargo" / "registry" / "cache",
            home / ".cargo" / "git" / "db",
            home / ".rustup" / "downloads",
            Path(environ["MISE_CACHE_DIR"]).expanduser() if environ.get("MISE_CACHE_DIR") else (xdg_cache / "mise"),
            home / ".local" / "share" / "mise" / "downloads",
            Path(environ["DENO_DIR"]).expanduser() if environ.get("DENO_DIR") else (xdg_cache / "deno"),
            (Path(environ["GRADLE_USER_HOME"]).expanduser() / "caches")
            if environ.get("GRADLE_USER_HOME")
            else (home / ".gradle" / "caches"),
            home / ".m2" / "repository",
            xdg_cache / "pypoetry",
            xdg_cache / "pdm",
            xdg_cache / "ms-playwright",
            xdg_cache / "puppeteer",
            Path(environ["CCACHE_DIR"]).expanduser() if environ.get("CCACHE_DIR") else (xdg_cache / "ccache"),
            Path(environ["SCCACHE_DIR"]).expanduser() if environ.get("SCCACHE_DIR") else (xdg_cache / "sccache"),
            (
                Path(environ["PRE_COMMIT_HOME"]).expanduser()
                if environ.get("PRE_COMMIT_HOME")
                else (xdg_cache / "pre-commit")
            ),
            (
                Path(environ["ZIG_GLOBAL_CACHE_DIR"]).expanduser()
                if environ.get("ZIG_GLOBAL_CACHE_DIR")
                else (xdg_cache / "zig")
            ),
            xdg_cache / "bazel",
            xdg_cache / "vcpkg",
            home / ".nuget" / "packages",
            xdg_cache / "ruff",
            xdg_cache / "mypy",
            Path(environ["WANDB_CACHE_DIR"]).expanduser() if environ.get("WANDB_CACHE_DIR") else (xdg_cache / "wandb"),
            (
                Path(environ["WANDB_ARTIFACT_DIR"]).expanduser()
                if environ.get("WANDB_ARTIFACT_DIR")
                else (home / ".local" / "share" / "wandb" / "artifacts")
            ),
            xdg_cache / "electron",
            xdg_cache / "electron-builder",
            xdg_cache / "Cypress",
            xdg_cache / "node-gyp",
            Path(environ["RATTLER_CACHE_DIR"]).expanduser()
            if environ.get("RATTLER_CACHE_DIR")
            else (xdg_cache / "rattler"),
            xdg_cache / "turbo",
            xdg_cache / "pipx",
            xdg_cache / "JetBrains",
        ]
        if not (home / ".npm" / "_cacache").exists() and (home / ".npm").exists():
            cands.append(home / ".npm")
        return _prune_nested_paths([p for p in _dedup_existing_or_candidate_paths(cands) if p.exists()])

    return []


def _prune_nested_paths(paths: list[Path]) -> list[Path]:
    """Remove a parent or child duplicate when one candidate directory contains another.

    Prefers the more specific child ONLY for `.npm/_cacache`; otherwise keeps the outer root.
    """
    if len(paths) <= 1:
        return paths
    resolved: list[tuple[Path, str]] = []
    for p in paths:
        try:
            rp = os.path.normpath(str(p.resolve()))
        except OSError:
            rp = os.path.normpath(str(p))
        resolved.append((p, rp))

    kept: list[Path] = []
    for p, rp in resolved:
        is_sub = False
        for other_p, other_rp in resolved:
            if p == other_p:
                continue
            if rp == other_rp:
                if str(other_p) < str(p):
                    is_sub = True
                    break
            elif rp.startswith(other_rp.rstrip(os.sep) + os.sep):
                is_sub = True
                break
        if not is_sub:
            kept.append(p)
    return kept


def scan_ecosystem(
    target: str,
    roots: list[Path],
    *,
    global_locks: dict[tuple[int, int], set[int]],
    env: dict[str, str] | None = None,
    home_dir: Path | None = None,
    now_epoch: float | None = None,
) -> AdapterScanResult:
    """Dispatch scan to the specialized adapter for `target` and summarize physical metrics."""
    now = time.time() if now_epoch is None else now_epoch
    if not roots:
        summary = EcosystemSummary(
            ecosystem=target,
            display_name=ECOSYSTEM_DISPLAY_NAMES.get(target, target),
            roots=[],
            exists=False,
        )
        return AdapterScanResult(summary=summary)

    items: list[CacheItem] = []
    findings: list[AuditFinding] = []
    item_inodes: dict[str, dict[tuple[int, int], tuple[int, int, int]]] = {}

    if target == "hf":
        _scan_huggingface(roots, items, findings, item_inodes, global_locks)
    elif target == "ollama":
        _scan_ollama(roots, items, findings, item_inodes, global_locks)
    elif target == "lmstudio":
        _scan_lmstudio(roots, items, findings, item_inodes, global_locks)
    elif target == "llamacpp":
        _scan_llamacpp(roots, items, findings, item_inodes, global_locks)
    elif target == "comfyui":
        _scan_comfyui(roots, items, findings, item_inodes, global_locks)
    elif target == "torch":
        _scan_torch_family(roots, items, findings, item_inodes, global_locks)
    elif target == "conda":
        _scan_conda_pkgs(roots, items, findings, item_inodes, global_locks)
    elif target == "uv":
        _scan_uv_cache(roots, items, findings, item_inodes, global_locks, env=env, home_dir=home_dir, now_epoch=now)
    elif target == "pip":
        _scan_generic_subdirs("pip", roots, items, findings, item_inodes, global_locks, now_epoch=now)
    elif target == "dev":
        _scan_generic_subdirs("dev", roots, items, findings, item_inodes, global_locks, now_epoch=now)

    # Apply active lock findings & protect locked items
    locked_bytes = 0
    for it in items:
        inodes = item_inodes.get(it.item_id, {})
        pids = find_locking_pids_for_inodes(inodes, global_locks)
        if pids:
            it.active_lock_pids = pids
            locked_bytes += it.physical_bytes
            findings.append(
                AuditFinding(
                    severity="warning",
                    code="ACTIVE_PROCESS_LOCK",
                    ecosystem=target,
                    title=f"Active process(es) {pids} currently hold open {it.label}",
                    path=it.path,
                    reclaimable_bytes=0,
                    recommendation="Stop the running inference/training process before cleaning this item.",
                )
            )

    phys, reclaim, shared = compute_aggregate_inode_totals([item_inodes.get(i.item_id, {}) for i in items])
    safe_inodes = [
        item_inodes.get(i.item_id, {})
        for i in items
        if i.safety == "safe" and not i.active_lock_pids
    ]
    _safe_phys, safe_reclaim, _safe_shared = compute_aggregate_inode_totals(safe_inodes)
    # If an ecosystem degraded items to caution (e.g. uv symlink mode), cap total reclaimable accordingly
    reclaimable_inodes = [
        item_inodes.get(i.item_id, {})
        for i in items
        if i.safety in ("safe", "cache") and not i.active_lock_pids
    ]
    _rec_phys, effective_reclaim, _rec_shared = compute_aggregate_inode_totals(reclaimable_inodes)

    summary = EcosystemSummary(
        ecosystem=target,
        display_name=ECOSYSTEM_DISPLAY_NAMES.get(target, target),
        roots=[str(r) for r in roots],
        exists=True,
        item_count=len(items),
        logical_bytes=sum(i.logical_bytes for i in items),
        physical_bytes=phys,
        safe_reclaimable_bytes=safe_reclaim,
        total_reclaimable_bytes=min(reclaim, effective_reclaim),
        shared_hardlink_bytes=shared,
        locked_bytes=locked_bytes,
    )
    return AdapterScanResult(summary=summary, items=items, findings=findings, item_inodes=item_inodes)


def _register_item(
    item: CacheItem,
    metrics: TreeMetrics,
    items: list[CacheItem],
    item_inodes: dict[str, dict[tuple[int, int], tuple[int, int, int]]],
) -> None:
    items.append(item)
    item_inodes[item.item_id] = metrics.inodes


def _merge_metrics(parts: list[TreeMetrics]) -> TreeMetrics:
    merged = TreeMetrics()
    for pm in parts:
        merged.logical_bytes += pm.logical_bytes
        merged.file_count += pm.file_count
        merged.broken_symlinks.extend(pm.broken_symlinks)
        merged.permission_errors.extend(pm.permission_errors)
        if pm.latest_mtime > merged.latest_mtime:
            merged.latest_mtime = pm.latest_mtime
        if pm.latest_atime > merged.latest_atime:
            merged.latest_atime = pm.latest_atime
        for key, (sz, nlink, refs) in pm.inodes.items():
            if key[0] == -1:
                merged.inodes[(-1, len(merged.inodes) + 1)] = (sz, nlink, refs)
            else:
                prev = merged.inodes.get(key)
                if prev is None:
                    merged.inodes[key] = (sz, nlink, refs)
                else:
                    merged.inodes[key] = (prev[0], prev[1], prev[2] + refs)
    phys = 0
    rec = 0
    s_files = 0
    s_bytes = 0
    for (_d, _i), (sz, nl, refs) in merged.inodes.items():
        phys += sz
        if nl <= 1 or refs >= nl:
            rec += sz
        else:
            s_files += 1
            s_bytes += sz
    merged.physical_bytes = phys
    merged.reclaimable_bytes = rec
    merged.shared_hardlink_files = s_files
    merged.shared_hardlink_bytes = s_bytes
    return merged


# ---------------------------------------------------------------------------
# 1. HuggingFace Hub & Xet Adapter
# ---------------------------------------------------------------------------


def _scan_huggingface(
    roots: list[Path],
    items: list[CacheItem],
    findings: list[AuditFinding],
    item_inodes: dict[str, dict[tuple[int, int], tuple[int, int, int]]],
    global_locks: dict[tuple[int, int], set[int]],
) -> None:
    del global_locks
    for root in roots:
        if root.name == "hub" and any(
            p.name.startswith(("models--", "datasets--", "spaces--")) for p in _safe_iterdir(root)
        ):
            _scan_hf_hub_dir(root, items, findings, item_inodes)
            continue

        hub_dir = root / "hub"
        if hub_dir.is_dir():
            _scan_hf_hub_dir(hub_dir, items, findings, item_inodes)

        for entry in _safe_iterdir(root):
            if entry.name == "hub":
                continue
            if entry.name.startswith(("models--", "datasets--", "spaces--")) and entry.is_dir():
                _scan_hf_repo_dir(entry, items, findings, item_inodes)
                continue
            if entry.name == "xet" and entry.is_dir():
                _scan_hf_xet_dir(entry, items, findings, item_inodes)
                continue
            m = measure_path(entry)
            if m.file_count == 0 and m.logical_bytes == 0:
                continue
            is_temp = entry.name.endswith((".tmp", ".incomplete", ".lock")) or entry.name.startswith(".tmp")
            item = CacheItem(
                ecosystem="hf",
                item_id=f"hf:aux:{entry}",
                label=f"hf/{entry.name}",
                path=str(entry),
                kind="temp_dir" if is_temp else "dataset",
                safety="safe" if is_temp else "cache",
                logical_bytes=m.logical_bytes,
                physical_bytes=m.physical_bytes,
                reclaimable_bytes=m.reclaimable_bytes,
                file_count=m.file_count,
                mtime=m.latest_mtime,
                atime=m.latest_atime,
                shared_hardlinks=m.shared_hardlink_files,
            )
            _register_item(item, m, items, item_inodes)


def _scan_hf_xet_dir(
    xet_dir: Path,
    items: list[CacheItem],
    findings: list[AuditFinding],
    item_inodes: dict[str, dict[tuple[int, int], tuple[int, int, int]]],
) -> None:
    del findings
    logs_dir = xet_dir / "logs"
    if logs_dir.is_dir():
        lm = measure_path(logs_dir)
        if lm.logical_bytes > 0:
            _register_item(
                CacheItem(
                    ecosystem="hf",
                    item_id=f"hf:xet-logs:{logs_dir}",
                    label="hf/xet/logs",
                    path=str(logs_dir),
                    kind="log",
                    safety="safe",
                    logical_bytes=lm.logical_bytes,
                    physical_bytes=lm.physical_bytes,
                    reclaimable_bytes=lm.reclaimable_bytes,
                    file_count=lm.file_count,
                    mtime=lm.latest_mtime,
                    atime=lm.latest_atime,
                ),
                lm,
                items,
                item_inodes,
            )

    chunk_dirs = [p for p in _safe_iterdir(xet_dir) if p.name != "logs"]
    if chunk_dirs:
        parts = [measure_path(p) for p in chunk_dirs]
        cm = _merge_metrics(parts)
        if cm.logical_bytes > 0 or cm.file_count > 0:
            _register_item(
                CacheItem(
                    ecosystem="hf",
                    item_id=f"hf:xet-chunks:{xet_dir}",
                    label="hf/xet/chunk-cache",
                    path=str(xet_dir),
                    kind="xet_cache",
                    safety="cache",
                    logical_bytes=cm.logical_bytes,
                    physical_bytes=cm.physical_bytes,
                    reclaimable_bytes=cm.reclaimable_bytes,
                    file_count=cm.file_count,
                    mtime=cm.latest_mtime,
                    atime=cm.latest_atime,
                    delete_targets=[str(p) for p in chunk_dirs],
                ),
                cm,
                items,
                item_inodes,
            )


def _scan_hf_hub_dir(
    hub_dir: Path,
    items: list[CacheItem],
    findings: list[AuditFinding],
    item_inodes: dict[str, dict[tuple[int, int], tuple[int, int, int]]],
) -> None:
    for entry in _safe_iterdir(hub_dir):
        if entry.name.startswith(("models--", "datasets--", "spaces--")) and entry.is_dir():
            _scan_hf_repo_dir(entry, items, findings, item_inodes)
        elif entry.name == ".locks":
            lm = measure_path(entry)
            if lm.logical_bytes > 0:
                _register_item(
                    CacheItem(
                        ecosystem="hf",
                        item_id=f"hf:locks:{entry}",
                        label="hf/hub/.locks",
                        path=str(entry),
                        kind="lock_dir",
                        safety="safe",
                        logical_bytes=lm.logical_bytes,
                        physical_bytes=lm.physical_bytes,
                        reclaimable_bytes=lm.reclaimable_bytes,
                        file_count=lm.file_count,
                        mtime=lm.latest_mtime,
                        atime=lm.latest_atime,
                    ),
                    lm,
                    items,
                    item_inodes,
                )


def _parse_hf_repo_label(dir_name: str) -> tuple[str, str]:
    """Return (kind, human_label) from `models--Org--Repo`."""
    parts = dir_name.split("--")
    prefix = parts[0]
    kind = "dataset" if prefix == "datasets" else ("space" if prefix == "spaces" else "model")
    if len(parts) >= 3:
        repo_id = "/".join(parts[1:])
    else:
        repo_id = dir_name
    return kind, repo_id


def _scan_hf_repo_dir(
    repo_dir: Path,
    items: list[CacheItem],
    findings: list[AuditFinding],
    item_inodes: dict[str, dict[tuple[int, int], tuple[int, int, int]]],
) -> None:
    repo_kind, repo_label = _parse_hf_repo_label(repo_dir.name)
    blobs_dir = repo_dir / "blobs"
    snaps_dir = repo_dir / "snapshots"
    refs_dir = repo_dir / "refs"

    # 1. Read active ref commits
    active_revs: set[str] = set()
    if refs_dir.is_dir():
        for rfile in _safe_rglob_files(refs_dir):
            try:
                rev = rfile.read_text(encoding="utf-8", errors="ignore").strip()
                if rev:
                    active_revs.add(rev)
            except OSError:
                continue

    # 2. Inventory blobs/ (separating incomplete downloads from complete blobs)
    complete_blobs: dict[str, tuple[Path, TreeMetrics]] = {}
    if blobs_dir.is_dir():
        for bpath in _safe_iterdir(blobs_dir):
            bname = bpath.name
            bm = measure_path(bpath)
            if bname.endswith((".incomplete", ".tmp", ".part")) or ".incomplete" in bname:
                short_bname = f"{bname[:12]}...incomplete" if len(bname) > 28 else bname
                _register_item(
                    CacheItem(
                        ecosystem="hf",
                        item_id=f"hf:incomplete:{bpath}",
                        label=f"{repo_label} ({short_bname})",
                        path=str(bpath),
                        kind="partial",
                        safety="safe",
                        logical_bytes=bm.logical_bytes,
                        physical_bytes=bm.physical_bytes,
                        reclaimable_bytes=bm.reclaimable_bytes,
                        file_count=bm.file_count,
                        mtime=bm.latest_mtime,
                        atime=bm.latest_atime,
                        notes="Interrupted HuggingFace download shard",
                    ),
                    bm,
                    items,
                    item_inodes,
                )
                findings.append(
                    AuditFinding(
                        severity="warning",
                        code="HF_INCOMPLETE_BLOB",
                        ecosystem="hf",
                        title=(
                            f"Incomplete download shard in {repo_label}: {short_bname} "
                            f"({format_size(bm.physical_bytes)})"
                        ),
                        path=str(bpath),
                        reclaimable_bytes=bm.reclaimable_bytes,
                        recommendation="Run `weightsweep clean --safe-only --apply` to reclaim interrupted shard.",
                    )
                )
            else:
                complete_blobs[bname] = (bpath, bm)

    # 3. Walk snapshots/<rev> to build blob reference graph & detect broken symlinks / GGUF quants
    rev_dirs = [d for d in _safe_iterdir(snaps_dir) if d.is_dir()] if snaps_dir.is_dir() else []
    blobs_by_rev: dict[str, set[str]] = {}
    all_referenced_blobs: set[str] = set()
    broken_links: list[Path] = []
    quant_sizes: dict[str, int] = {}

    if rev_dirs and not active_revs:
        # If `refs/` is missing, treat the newest snapshot as active so we don't falsely treat all revs as stale
        newest = max(rev_dirs, key=lambda d: _safe_mtime(d))
        active_revs.add(newest.name)

    for rdir in rev_dirs:
        rev_name = rdir.name
        ref_set: set[str] = set()
        blobs_by_rev[rev_name] = ref_set
        for entry in _safe_walk_entries(rdir):
            quant = extract_quantization(entry.name)
            try:
                st = os.lstat(entry)
            except OSError:
                continue
            if os.path.islink(entry):
                try:
                    raw_target = os.readlink(entry)
                    resolved = (entry.parent / raw_target).resolve()
                except OSError:
                    broken_links.append(entry)
                    continue
                if not resolved.exists():
                    broken_links.append(entry)
                    continue
                bname = resolved.name
                if resolved.parent == blobs_dir.resolve() or bname in complete_blobs:
                    ref_set.add(bname)
                    all_referenced_blobs.add(bname)
                    if quant and rev_name in active_revs and bname in complete_blobs:
                        quant_sizes[quant] = quant_sizes.get(quant, 0) + complete_blobs[bname][1].physical_bytes
            elif os.path.isfile(entry) and quant and rev_name in active_revs:
                quant_sizes[quant] = quant_sizes.get(quant, 0) + st.st_size

    if broken_links:
        bm_parts = [measure_path(p) for p in broken_links]
        bm_merged = _merge_metrics(bm_parts)
        _register_item(
            CacheItem(
                ecosystem="hf",
                item_id=f"hf:broken-links:{repo_dir}",
                label=f"{repo_label} ({len(broken_links)} broken symlink(s))",
                path=str(snaps_dir),
                kind="broken_symlink",
                safety="safe",
                logical_bytes=0,
                physical_bytes=0,
                reclaimable_bytes=0,
                file_count=len(broken_links),
                mtime=bm_merged.latest_mtime,
                delete_targets=[str(p) for p in broken_links],
                notes="Dangling snapshot symlinks pointing to missing blobs",
            ),
            bm_merged,
            items,
            item_inodes,
        )
        findings.append(
            AuditFinding(
                severity="warning",
                code="HF_BROKEN_SNAPSHOT_LINK",
                ecosystem="hf",
                title=f"{len(broken_links)} broken snapshot symlink(s) in {repo_label}",
                path=str(snaps_dir),
                reclaimable_bytes=0,
                recommendation="Run `weightsweep clean --safe-only --apply` to prune broken links.",
            )
        )

    # 4. Unreferenced orphan blobs (store-only blobs invisible to snapshots, e.g. huggingface_hub#5145)
    orphan_blobs = [
        (bname, bpath, bm)
        for bname, (bpath, bm) in sorted(complete_blobs.items())
        if bname not in all_referenced_blobs
    ]
    for bname, bpath, bm in orphan_blobs:
        _register_item(
            CacheItem(
                ecosystem="hf",
                item_id=f"hf:orphan:{bpath}",
                label=f"{repo_label} [orphan blob {bname[:12]}]",
                path=str(bpath),
                kind="orphan_blob",
                safety="safe",
                logical_bytes=bm.logical_bytes,
                physical_bytes=bm.physical_bytes,
                reclaimable_bytes=bm.reclaimable_bytes,
                file_count=1,
                mtime=bm.latest_mtime,
                atime=bm.latest_atime,
                notes="Unreferenced HuggingFace blob not linked by any snapshot",
            ),
            bm,
            items,
            item_inodes,
        )
        findings.append(
            AuditFinding(
                severity="warning",
                code="HF_ORPHAN_BLOB",
                ecosystem="hf",
                title=f"Orphan unreferenced blob in {repo_label}: {bname[:16]}... ({format_size(bm.physical_bytes)})",
                path=str(bpath),
                reclaimable_bytes=bm.reclaimable_bytes,
                recommendation="Run `weightsweep clean --safe-only --apply` to remove unreferenced blob.",
            )
        )

    # 5. Stale non-active revisions and their exclusive blobs
    active_blob_union: set[str] = set()
    for rev in active_revs:
        active_blob_union.update(blobs_by_rev.get(rev, set()))

    stale_revs = [rdir for rdir in rev_dirs if rdir.name not in active_revs]
    # Count how many stale revisions reference each non-active blob so exclusive targets don't collide
    stale_blob_refcount: dict[str, int] = {}
    for rdir in stale_revs:
        for bname in blobs_by_rev.get(rdir.name, set()):
            if bname not in active_blob_union:
                stale_blob_refcount[bname] = stale_blob_refcount.get(bname, 0) + 1

    claimed_stale_blobs: set[str] = set()
    for rdir in stale_revs:
        rev_name = rdir.name
        exclusive_blobs = [
            complete_blobs[bname][0]
            for bname in sorted(blobs_by_rev.get(rev_name, set()))
            if bname not in active_blob_union
            and bname in complete_blobs
            and stale_blob_refcount.get(bname, 0) == 1
        ]
        claimed_stale_blobs.update(p.name for p in exclusive_blobs)
        targets = [rdir, *exclusive_blobs]
        sm = _merge_metrics([measure_path(t) for t in targets])
        _register_item(
            CacheItem(
                ecosystem="hf",
                item_id=f"hf:oldrev:{rdir}",
                label=f"{repo_label} @ stale rev {rev_name[:8]}",
                path=str(rdir),
                kind="old_revision",
                safety="safe",
                logical_bytes=sm.logical_bytes,
                physical_bytes=sm.physical_bytes,
                reclaimable_bytes=sm.reclaimable_bytes,
                file_count=sm.file_count,
                mtime=sm.latest_mtime,
                atime=sm.latest_atime,
                delete_targets=[str(t) for t in targets],
                notes=f"Superseded snapshot revision ({len(exclusive_blobs)} exclusive blob(s))",
            ),
            sm,
            items,
            item_inodes,
        )
        findings.append(
            AuditFinding(
                severity="info",
                code="HF_STALE_REVISION",
                ecosystem="hf",
                title=(
                    f"Superseded revision {rev_name[:8]} in {repo_label} "
                    f"({format_size(sm.physical_bytes)} exclusive)"
                ),
                path=str(rdir),
                reclaimable_bytes=sm.reclaimable_bytes,
                recommendation=(
                    "Safe to prune superseded snapshot revisions with `weightsweep clean --safe-only --apply`."
                ),
            )
        )

    if len(quant_sizes) >= 2:
        breakdown = ", ".join(f"{q}: {format_size(sz)}" for q, sz in sorted(quant_sizes.items()))
        redundant_q = sum(quant_sizes.values()) - min(quant_sizes.values())
        findings.append(
            AuditFinding(
                severity="info",
                code="HF_MULTI_QUANT_VARIANTS",
                ecosystem="hf",
                title=f"Multiple quantization variants cached in {repo_label} ({breakdown})",
                path=str(repo_dir),
                reclaimable_bytes=redundant_q,
                recommendation="Keep your preferred quantization and delete redundant GGUF variants if disk is tight.",
            )
        )

    # 6. Active model/dataset item (active blobs + non-orphan repo files not already emitted as separate safe items)
    accounted_blobs = {bname for bname, _, _ in orphan_blobs} | claimed_stale_blobs
    active_parts: list[TreeMetrics] = []
    content_hashes: dict[str, int] = {}
    for bname, (_bpath, bm) in complete_blobs.items():
        if bname not in accounted_blobs:
            active_parts.append(bm)
            if is_hex64(bname):
                content_hashes[bname.lower()] = bm.physical_bytes
    for rev in sorted(active_revs):
        cand = snaps_dir / rev
        if cand.exists():
            active_parts.append(measure_path(cand))
    if refs_dir.exists():
        active_parts.append(measure_path(refs_dir))

    # Fallback for non-standard repo layout without blobs/snapshots (e.g. git clone style)
    if not blobs_dir.exists() and not snaps_dir.exists():
        active_parts.append(measure_path(repo_dir))

    am = _merge_metrics(active_parts)
    if am.physical_bytes > 0 or active_revs:
        only_quant = next(iter(quant_sizes.keys())) if len(quant_sizes) == 1 else None
        _register_item(
            CacheItem(
                ecosystem="hf",
                item_id=f"hf:{repo_kind}:{repo_dir}",
                label=repo_label,
                path=str(repo_dir),
                kind=repo_kind,
                safety="cache",
                logical_bytes=am.logical_bytes,
                physical_bytes=am.physical_bytes,
                reclaimable_bytes=am.reclaimable_bytes,
                file_count=am.file_count,
                mtime=am.latest_mtime,
                atime=am.latest_atime,
                shared_hardlinks=am.shared_hardlink_files,
                model_family=normalize_model_family(repo_label) if repo_kind == "model" else None,
                quantization=only_quant,
                content_hashes=content_hashes,
            ),
            am,
            items,
            item_inodes,
        )


# ---------------------------------------------------------------------------
# 2. Ollama Content-Addressed Manifest & Blob Graph Adapter
# ---------------------------------------------------------------------------


def _scan_ollama(
    roots: list[Path],
    items: list[CacheItem],
    findings: list[AuditFinding],
    item_inodes: dict[str, dict[tuple[int, int], tuple[int, int, int]]],
    global_locks: dict[tuple[int, int], set[int]],
) -> None:
    del global_locks
    for root in roots:
        manifests_root = root / "manifests"
        blobs_root = root / "blobs"

        # 1. Inventory blobs/
        complete_blobs: dict[str, tuple[Path, TreeMetrics]] = {}
        if blobs_root.is_dir():
            for bpath in _safe_iterdir(blobs_root):
                bname = bpath.name
                bm = measure_path(bpath)
                if "-partial" in bname or bname.endswith((".part", ".tmp", ".incomplete")):
                    _register_item(
                        CacheItem(
                            ecosystem="ollama",
                            item_id=f"ollama:partial:{bpath}",
                            label=f"ollama partial ({bname[:28]})",
                            path=str(bpath),
                            kind="partial",
                            safety="safe",
                            logical_bytes=bm.logical_bytes,
                            physical_bytes=bm.physical_bytes,
                            reclaimable_bytes=bm.reclaimable_bytes,
                            file_count=bm.file_count,
                            mtime=bm.latest_mtime,
                            atime=bm.latest_atime,
                            notes="Interrupted Ollama pull partial shard",
                        ),
                        bm,
                        items,
                        item_inodes,
                    )
                    findings.append(
                        AuditFinding(
                            severity="warning",
                            code="OLLAMA_PARTIAL_BLOB",
                            ecosystem="ollama",
                            title=f"Interrupted Ollama download shard {bname[:32]} ({format_size(bm.physical_bytes)})",
                            path=str(bpath),
                            reclaimable_bytes=bm.reclaimable_bytes,
                            recommendation="Run `weightsweep clean --safe-only --apply` to remove partial download.",
                        )
                    )
                else:
                    complete_blobs[bname] = (bpath, bm)

        # 2. Parse manifests/ and compute reference counts across models
        manifest_records: list[tuple[Path, str, list[str]]] = []
        blob_ref_counts: dict[str, int] = {}
        corrupt_manifest_count = 0

        if manifests_root.is_dir():
            for mfile in sorted(_safe_rglob_files(manifests_root)):
                rel = mfile.relative_to(manifests_root).parts
                label = _format_ollama_manifest_label(rel)
                try:
                    payload = json.loads(mfile.read_text(encoding="utf-8"))
                    if not isinstance(payload, dict):
                        raise ValueError("Manifest root is not a JSON object")
                except (OSError, json.JSONDecodeError, ValueError) as exc:
                    corrupt_manifest_count += 1
                    findings.append(
                        AuditFinding(
                            severity="error",
                            code="OLLAMA_CORRUPT_MANIFEST",
                            ecosystem="ollama",
                            title=f"Corrupted Ollama manifest {label}: {exc}",
                            path=str(mfile),
                            reclaimable_bytes=0,
                            recommendation=(
                                "Inspect or re-pull the affected Ollama model manifest before pruning blobs."
                            ),
                        )
                    )
                    continue

                digests: list[str] = []
                cfg = payload.get("config")
                if isinstance(cfg, dict) and isinstance(cfg.get("digest"), str):
                    digests.append(_digest_to_blob_name(cfg["digest"]))
                layers = payload.get("layers")
                if isinstance(layers, list):
                    for layer in layers:
                        if isinstance(layer, dict) and isinstance(layer.get("digest"), str):
                            digests.append(_digest_to_blob_name(layer["digest"]))

                dedup_digests = list(dict.fromkeys(digests))
                for bname in dedup_digests:
                    blob_ref_counts[bname] = blob_ref_counts.get(bname, 0) + 1
                    if bname not in complete_blobs:
                        findings.append(
                            AuditFinding(
                                severity="error",
                                code="OLLAMA_MISSING_BLOB",
                                ecosystem="ollama",
                                title=f"Model {label} references missing blob {bname[:23]}...",
                                path=str(mfile),
                                reclaimable_bytes=0,
                                recommendation=f"Re-pull `{label}` via `ollama pull {label}` to repair missing layer.",
                            )
                        )
                manifest_records.append((mfile, label, dedup_digests))

        # 3. Emit orphaned blobs not referenced by ANY manifest (ollama/ollama#18595)
        for bname, (bpath, bm) in sorted(complete_blobs.items()):
            if bname not in blob_ref_counts:
                # If a manifest was corrupted/unreadable, protect orphan blobs as 'caution' to prevent accidental loss!
                orphan_safety = "caution" if corrupt_manifest_count > 0 else "safe"
                _register_item(
                    CacheItem(
                        ecosystem="ollama",
                        item_id=f"ollama:orphan:{bpath}",
                        label=f"ollama orphan blob ({bname[:23]}...)",
                        path=str(bpath),
                        kind="orphan_blob",
                        safety=orphan_safety,
                        logical_bytes=bm.logical_bytes,
                        physical_bytes=bm.physical_bytes,
                        reclaimable_bytes=bm.reclaimable_bytes if orphan_safety == "safe" else 0,
                        file_count=1,
                        mtime=bm.latest_mtime,
                        atime=bm.latest_atime,
                        notes=(
                            "Held as caution due to corrupted manifest in store"
                            if corrupt_manifest_count > 0
                            else "Unreferenced Ollama blob with zero manifest links"
                        ),
                    ),
                    bm,
                    items,
                    item_inodes,
                )
                findings.append(
                    AuditFinding(
                        severity="warning",
                        code="OLLAMA_ORPHAN_BLOB",
                        ecosystem="ollama",
                        title=f"Orphaned Ollama blob {bname[:23]}... ({format_size(bm.physical_bytes)})",
                        path=str(bpath),
                        reclaimable_bytes=bm.reclaimable_bytes if orphan_safety == "safe" else 0,
                        recommendation=(
                            "Repair corrupted manifest first before deleting unreferenced blobs."
                            if corrupt_manifest_count > 0
                            else "Run `weightsweep clean --safe-only --apply` to reclaim orphaned Ollama blob."
                        ),
                    )
                )

        # 4. Emit registered Ollama models (only deleting exclusive blobs when a single model is pruned!)
        for mfile, label, digests in manifest_records:
            mm = measure_path(mfile)
            all_parts = [mm]
            exclusive_targets = [str(mfile)]
            shared_layer_bytes = 0
            content_hashes: dict[str, int] = {}

            for bname in digests:
                entry = complete_blobs.get(bname)
                if entry is None:
                    continue
                bpath, bm = entry
                all_parts.append(bm)
                if bname.startswith("sha256-") and is_hex64(bname[7:]):
                    content_hashes[bname[7:].lower()] = bm.physical_bytes
                if blob_ref_counts.get(bname, 0) == 1:
                    exclusive_targets.append(str(bpath))
                else:
                    shared_layer_bytes += bm.physical_bytes

            total_m = _merge_metrics(all_parts)
            excl_m = _merge_metrics([measure_path(Path(t)) for t in exclusive_targets])
            note = (
                f"Shares {format_size(shared_layer_bytes)} base layer(s) with sibling tags"
                if shared_layer_bytes > 0
                else ""
            )
            _register_item(
                CacheItem(
                    ecosystem="ollama",
                    item_id=f"ollama:model:{mfile}",
                    label=label,
                    path=str(mfile),
                    kind="model",
                    safety="cache",
                    logical_bytes=total_m.logical_bytes,
                    physical_bytes=total_m.physical_bytes,
                    reclaimable_bytes=excl_m.reclaimable_bytes,
                    file_count=len(exclusive_targets),
                    mtime=max(mm.latest_mtime, total_m.latest_mtime),
                    atime=total_m.latest_atime,
                    model_family=normalize_model_family(label),
                    quantization=extract_quantization(label),
                    content_hashes=content_hashes,
                    notes=note,
                    delete_targets=exclusive_targets,
                ),
                total_m,
                items,
                item_inodes,
            )


def _digest_to_blob_name(digest: str) -> str:
    return digest.replace(":", "-")


def _format_ollama_manifest_label(rel_parts: tuple[str, ...]) -> str:
    """Turn ('registry.ollama.ai', 'library', 'llama3.1', '8b') into 'llama3.1:8b'."""
    if len(rel_parts) >= 4:
        reg, ns, model, tag = rel_parts[0], rel_parts[1], rel_parts[2], "/".join(rel_parts[3:])
        if reg == "registry.ollama.ai" and ns == "library":
            return f"{model}:{tag}"
        if reg == "registry.ollama.ai":
            return f"{ns}/{model}:{tag}"
        return f"{reg}/{ns}/{model}:{tag}"
    if len(rel_parts) == 3:
        ns, model, tag = rel_parts
        return f"{model}:{tag}" if ns == "library" else f"{ns}/{model}:{tag}"
    if len(rel_parts) == 2:
        return f"{rel_parts[0]}:{rel_parts[1]}"
    return "/".join(rel_parts)


# ---------------------------------------------------------------------------
# 3. LM Studio Adapter
# ---------------------------------------------------------------------------


def _scan_lmstudio(
    roots: list[Path],
    items: list[CacheItem],
    findings: list[AuditFinding],
    item_inodes: dict[str, dict[tuple[int, int], tuple[int, int, int]]],
    global_locks: dict[tuple[int, int], set[int]],
) -> None:
    del global_locks
    for root in roots:
        for fpath in sorted(_safe_rglob_files(root)):
            rel = fpath.relative_to(root)
            fm = measure_path(fpath)
            lower = fpath.name.lower()
            if lower.endswith((".part", ".download", ".incomplete", ".tmp")):
                _register_item(
                    CacheItem(
                        ecosystem="lmstudio",
                        item_id=f"lmstudio:partial:{fpath}",
                        label=str(rel),
                        path=str(fpath),
                        kind="partial",
                        safety="safe",
                        logical_bytes=fm.logical_bytes,
                        physical_bytes=fm.physical_bytes,
                        reclaimable_bytes=fm.reclaimable_bytes,
                        file_count=1,
                        mtime=fm.latest_mtime,
                        atime=fm.latest_atime,
                        notes="Interrupted LM Studio download",
                    ),
                    fm,
                    items,
                    item_inodes,
                )
                findings.append(
                    AuditFinding(
                        severity="warning",
                        code="LMSTUDIO_PARTIAL_DOWNLOAD",
                        ecosystem="lmstudio",
                        title=f"Incomplete LM Studio download {rel} ({format_size(fm.physical_bytes)})",
                        path=str(fpath),
                        reclaimable_bytes=fm.reclaimable_bytes,
                        recommendation="Run `weightsweep clean --safe-only --apply` to clean interrupted download.",
                    )
                )
            else:
                fam_source = rel.parts[-2] if len(rel.parts) >= 2 else fpath.stem
                _register_item(
                    CacheItem(
                        ecosystem="lmstudio",
                        item_id=f"lmstudio:model:{fpath}",
                        label=str(rel),
                        path=str(fpath),
                        kind="model",
                        safety="cache",
                        logical_bytes=fm.logical_bytes,
                        physical_bytes=fm.physical_bytes,
                        reclaimable_bytes=fm.reclaimable_bytes,
                        file_count=1,
                        mtime=fm.latest_mtime,
                        atime=fm.latest_atime,
                        model_family=normalize_model_family(fam_source),
                        quantization=extract_quantization(fpath.name),
                    ),
                    fm,
                    items,
                    item_inodes,
                )


# ---------------------------------------------------------------------------
# 3b. llama.cpp (`~/.cache/llama.cpp`) Adapter
# ---------------------------------------------------------------------------


def _scan_llamacpp(
    roots: list[Path],
    items: list[CacheItem],
    findings: list[AuditFinding],
    item_inodes: dict[str, dict[tuple[int, int], tuple[int, int, int]]],
    global_locks: dict[tuple[int, int], set[int]],
) -> None:
    del global_locks
    for root in roots:
        all_files = sorted(_safe_rglob_files(root))
        file_set = {str(p) for p in all_files}
        for fpath in all_files:
            lower = fpath.name.lower()
            # Skip tiny `.etag` sidecars when paired with their parent model file
            if lower.endswith(".etag") and str(fpath)[:-5] in file_set:
                continue
            rel = fpath.relative_to(root)
            fm = measure_path(fpath)
            if fm.logical_bytes == 0 and fm.file_count == 0:
                continue
            is_partial = lower.endswith(
                (".downloadinprogress", ".part", ".partial", ".incomplete", ".tmp")
            )
            if is_partial:
                _register_item(
                    CacheItem(
                        ecosystem="llamacpp",
                        item_id=f"llamacpp:partial:{fpath}",
                        label=f"llama.cpp/{rel}",
                        path=str(fpath),
                        kind="partial",
                        safety="safe",
                        logical_bytes=fm.logical_bytes,
                        physical_bytes=fm.physical_bytes,
                        reclaimable_bytes=fm.reclaimable_bytes,
                        file_count=1,
                        mtime=fm.latest_mtime,
                        atime=fm.latest_atime,
                        notes="Interrupted llama.cpp HuggingFace download",
                    ),
                    fm,
                    items,
                    item_inodes,
                )
                findings.append(
                    AuditFinding(
                        severity="warning",
                        code="LLAMACPP_PARTIAL_DOWNLOAD",
                        ecosystem="llamacpp",
                        title=f"Incomplete llama.cpp download {rel} ({format_size(fm.physical_bytes)})",
                        path=str(fpath),
                        reclaimable_bytes=fm.reclaimable_bytes,
                        recommendation="Run `weightsweep clean --target llamacpp --safe-only --apply` to remove.",
                    )
                )
            else:
                targets = [str(fpath)]
                etag_sidecar = Path(f"{fpath}.etag")
                if str(etag_sidecar) in file_set:
                    targets.append(str(etag_sidecar))
                is_weight = lower.endswith((".gguf", ".bin", ".safetensors"))
                _register_item(
                    CacheItem(
                        ecosystem="llamacpp",
                        item_id=f"llamacpp:model:{fpath}",
                        label=f"llama.cpp/{rel}",
                        path=str(fpath),
                        kind="model" if is_weight else "cache_dir",
                        safety="cache",
                        logical_bytes=fm.logical_bytes,
                        physical_bytes=fm.physical_bytes,
                        reclaimable_bytes=fm.reclaimable_bytes,
                        file_count=len(targets),
                        mtime=fm.latest_mtime,
                        atime=fm.latest_atime,
                        model_family=normalize_model_family(fpath.stem) if is_weight else None,
                        quantization=extract_quantization(fpath.name) if is_weight else None,
                        delete_targets=targets,
                    ),
                    fm,
                    items,
                    item_inodes,
                )


# ---------------------------------------------------------------------------
# 3c. ComfyUI (`models/` & `extra_model_paths.yaml`) Adapter
# ---------------------------------------------------------------------------


def _looks_like_comfyui_models_dir(directory: Path) -> bool:
    if not directory.is_dir():
        return False
    hits = 0
    for child in _safe_iterdir(directory):
        if child.is_dir() and child.name.lower() in _COMFYUI_MODEL_SUBDIRS:
            hits += 1
            if hits >= 2:
                return True
    return False


def _parse_comfyui_extra_model_paths(yaml_path: Path) -> list[Path]:
    """Zero-dependency conservative parser for ComfyUI `extra_model_paths.yaml`."""
    if not yaml_path.is_file():
        return []
    try:
        raw = yaml_path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return []

    found: list[Path] = []
    current_base: Path | None = None
    in_block = False
    for line in raw.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        indent = len(line) - len(line.lstrip(" "))
        if indent == 0 and stripped.endswith(":"):
            current_base = None
            in_block = True
            continue
        if not in_block:
            continue
        m = re.match(r"^([A-Za-z0-9_.-]+)\s*:\s*(.*)$", stripped)
        if not m:
            continue
        key, val = m.group(1).strip().lower(), m.group(2).strip().strip("'\"")
        if not val or val.startswith("|") or val.startswith(">"):
            continue
        if key == "base_path":
            bp = Path(val).expanduser()
            current_base = bp if bp.is_absolute() else (yaml_path.parent / bp)
            if current_base.is_dir() and _looks_like_comfyui_models_dir(current_base):
                found.append(current_base)
        elif key in _COMFYUI_MODEL_SUBDIRS:
            p = Path(val).expanduser()
            resolved = p if p.is_absolute() else ((current_base / p) if current_base else (yaml_path.parent / p))
            if resolved.is_dir():
                found.append(resolved)
    return found


def _scan_comfyui(
    roots: list[Path],
    items: list[CacheItem],
    findings: list[AuditFinding],
    item_inodes: dict[str, dict[tuple[int, int], tuple[int, int, int]]],
    global_locks: dict[tuple[int, int], set[int]],
) -> None:
    del global_locks
    weight_exts = (".safetensors", ".ckpt", ".pt", ".pth", ".bin", ".gguf", ".onnx")
    partial_exts = (".part", ".partial", ".incomplete", ".tmp", ".download")
    for root in roots:
        for fpath in sorted(_safe_rglob_files(root)):
            lower = fpath.name.lower()
            is_partial = lower.endswith(partial_exts)
            is_weight = lower.endswith(weight_exts)
            if not is_partial and not is_weight:
                continue
            rel = fpath.relative_to(root)
            fm = measure_path(fpath)
            if fm.logical_bytes == 0:
                continue
            prefix = root.name if root.name.lower() in _COMFYUI_MODEL_SUBDIRS else "comfyui"
            label = f"{prefix}/{rel}"
            if is_partial:
                _register_item(
                    CacheItem(
                        ecosystem="comfyui",
                        item_id=f"comfyui:partial:{fpath}",
                        label=label,
                        path=str(fpath),
                        kind="partial",
                        safety="safe",
                        logical_bytes=fm.logical_bytes,
                        physical_bytes=fm.physical_bytes,
                        reclaimable_bytes=fm.reclaimable_bytes,
                        file_count=1,
                        mtime=fm.latest_mtime,
                        atime=fm.latest_atime,
                        notes="Interrupted ComfyUI model download",
                    ),
                    fm,
                    items,
                    item_inodes,
                )
                findings.append(
                    AuditFinding(
                        severity="warning",
                        code="COMFYUI_PARTIAL_DOWNLOAD",
                        ecosystem="comfyui",
                        title=f"Incomplete ComfyUI weight {label} ({format_size(fm.physical_bytes)})",
                        path=str(fpath),
                        reclaimable_bytes=fm.reclaimable_bytes,
                        recommendation="Run `weightsweep clean --target comfyui --safe-only --apply` to remove.",
                    )
                )
            else:
                _register_item(
                    CacheItem(
                        ecosystem="comfyui",
                        item_id=f"comfyui:model:{fpath}",
                        label=label,
                        path=str(fpath),
                        kind="model",
                        safety="cache",
                        logical_bytes=fm.logical_bytes,
                        physical_bytes=fm.physical_bytes,
                        reclaimable_bytes=fm.reclaimable_bytes,
                        file_count=1,
                        mtime=fm.latest_mtime,
                        atime=fm.latest_atime,
                        model_family=normalize_model_family(fpath.stem),
                        quantization=extract_quantization(fpath.name),
                    ),
                    fm,
                    items,
                    item_inodes,
                )


def _default_torchinductor_tmp_dir() -> Path | None:
    """Locate `/tmp/torchinductor_<user>` if it exists and is owned by the current user."""
    try:
        user = getpass.getuser()
    except Exception:
        user = os.environ.get("USER") or ""
    if not user:
        return None
    cand = Path(tempfile.gettempdir()) / f"torchinductor_{user}"
    try:
        if not cand.is_dir() or cand.is_symlink():
            return None
        if hasattr(os, "getuid") and cand.lstat().st_uid != os.getuid():
            return None
    except OSError:
        return None
    return cand


# ---------------------------------------------------------------------------
# 4. PyTorch / Whisper / vLLM / SGLang / Triton / CUDA JIT Adapter
# ---------------------------------------------------------------------------


def _is_jit_kernel_cache_root(root: Path) -> bool:
    name = root.name
    if name in ("vllm", "sglang", "flashinfer", "ComputeCache", "cupy", "numba", "torch_extensions", "jax"):
        return True
    if name == "cache" and root.parent.name in (".triton", "triton"):
        return True
    if name.startswith("torchinductor_"):
        return True
    return False


def _jit_cache_display_label(root: Path) -> str:
    if root.name == "cache" and root.parent.name in (".triton", "triton"):
        return "triton/cache (JIT kernels)"
    if root.name == "ComputeCache":
        return "nv/ComputeCache (CUDA PTX JIT)"
    if root.name.startswith("torchinductor_"):
        return f"{root.name} (TorchInductor JIT)"
    return f"{root.name} (compiled kernel/asset cache)"


def _scan_torch_family(
    roots: list[Path],
    items: list[CacheItem],
    findings: list[AuditFinding],
    item_inodes: dict[str, dict[tuple[int, int], tuple[int, int, int]]],
    global_locks: dict[tuple[int, int], set[int]],
) -> None:
    del global_locks
    for root in roots:
        if _is_jit_kernel_cache_root(root):
            rm = measure_path(root)
            if rm.logical_bytes == 0 and rm.file_count == 0:
                continue
            children = [str(c) for c in _safe_iterdir(root)]
            if not children:
                continue
            _register_item(
                CacheItem(
                    ecosystem="torch",
                    item_id=f"torch:jit:{root}",
                    label=_jit_cache_display_label(root),
                    path=str(root),
                    kind="jit_cache",
                    safety="cache",
                    logical_bytes=rm.logical_bytes,
                    physical_bytes=rm.physical_bytes,
                    reclaimable_bytes=rm.reclaimable_bytes,
                    file_count=rm.file_count,
                    mtime=rm.latest_mtime,
                    atime=rm.latest_atime,
                    shared_hardlinks=rm.shared_hardlink_files,
                    notes="Auto-recompiled GPU/LLM kernel cache (safe to rebuild on next run)",
                    delete_targets=children,
                ),
                rm,
                items,
                item_inodes,
            )
            continue

        sub_prefix = root.name
        entries = _safe_iterdir(root)
        # Dive one level deeper for `torch/hub/checkpoints` so individual weights can be LRU-pruned
        expanded_entries: list[Path] = []
        for entry in entries:
            if entry.name == "hub" and entry.is_dir():
                ckpts = entry / "checkpoints"
                if ckpts.is_dir():
                    expanded_entries.extend(_safe_iterdir(ckpts))
                    for other in _safe_iterdir(entry):
                        if other.name != "checkpoints":
                            expanded_entries.append(other)
                else:
                    expanded_entries.extend(_safe_iterdir(entry))
            else:
                expanded_entries.append(entry)

        for entry in expanded_entries:
            em = measure_path(entry)
            if em.logical_bytes == 0 and em.file_count == 0:
                continue
            lower = entry.name.lower()
            is_partial = lower.endswith((".partial", ".part", ".tmp", ".incomplete")) or lower.startswith(".tmp")
            is_weight = lower.endswith((".pt", ".pth", ".bin", ".safetensors", ".gguf", ".onnx", ".ckpt"))
            label = f"{sub_prefix}/{entry.name}"
            if is_partial:
                findings.append(
                    AuditFinding(
                        severity="warning",
                        code="TORCH_PARTIAL_CACHE",
                        ecosystem="torch",
                        title=f"Incomplete checkpoint/cache file {label} ({format_size(em.physical_bytes)})",
                        path=str(entry),
                        reclaimable_bytes=em.reclaimable_bytes,
                        recommendation="Run `weightsweep clean --safe-only --apply` to clean partial artifact.",
                    )
                )
            _register_item(
                CacheItem(
                    ecosystem="torch",
                    item_id=f"torch:{entry}",
                    label=label,
                    path=str(entry),
                    kind="partial" if is_partial else ("model" if is_weight else "cache_dir"),
                    safety="safe" if is_partial else "cache",
                    logical_bytes=em.logical_bytes,
                    physical_bytes=em.physical_bytes,
                    reclaimable_bytes=em.reclaimable_bytes,
                    file_count=em.file_count,
                    mtime=em.latest_mtime,
                    atime=em.latest_atime,
                    shared_hardlinks=em.shared_hardlink_files,
                    model_family=normalize_model_family(entry.stem) if is_weight else None,
                    quantization=extract_quantization(entry.name) if is_weight else None,
                ),
                em,
                items,
                item_inodes,
            )


# ---------------------------------------------------------------------------
# 5. Conda / Mamba / Miniforge `pkgs/` Hardlink-Aware Adapter
# ---------------------------------------------------------------------------


_CONDA_SUBDIR_NAMES: frozenset[str] = frozenset(
    {
        "noarch",
        "linux-64",
        "linux-aarch64",
        "linux-ppc64le",
        "linux-s390x",
        "osx-64",
        "osx-arm64",
        "win-64",
        "win-arm64",
    }
)


def _collect_conda_pkg_entries(root: Path) -> list[tuple[Path, str]]:
    """Expand modern Conda/Mamba 2.x `pkgs/https/<host>/<channel...>/<subdir>/...` trees
    (including deep mirror URLs like `mirrors.ustc.edu.cn/anaconda/cloud/conda-forge/linux-64`)
    alongside classic flat `pkgs/` entries so every `.conda` tarball and extracted package
    receives individual hardlink & safe-clean accounting.
    """
    out: list[tuple[Path, str]] = []
    for entry in _safe_iterdir(root):
        if entry.name in ("https", "http") and entry.is_dir() and not entry.is_symlink():
            stack: list[tuple[Path, int]] = [(entry, 0)]
            while stack:
                cur, depth = stack.pop()
                children = _safe_iterdir(cur)
                if not children:
                    continue
                is_pkg_bucket = (
                    cur.name in _CONDA_SUBDIR_NAMES
                    or depth >= 8
                    or any(
                        c.name == "urls.txt"
                        or (c.is_file() and c.name.endswith((".conda", ".tar.bz2")))
                        or (c.is_dir() and not c.is_symlink() and (c / "info").is_dir())
                        for c in children
                    )
                )
                if is_pkg_bucket:
                    rel_bucket = cur.relative_to(root).as_posix()
                    for child in children:
                        out.append((child, f"{rel_bucket}/{child.name}"))
                else:
                    for child in children:
                        if child.is_dir() and not child.is_symlink():
                            stack.append((child, depth + 1))
                        else:
                            out.append((child, child.relative_to(root).as_posix()))
        else:
            out.append((entry, entry.name))
    return out


def _scan_conda_pkgs(
    roots: list[Path],
    items: list[CacheItem],
    findings: list[AuditFinding],
    item_inodes: dict[str, dict[tuple[int, int], tuple[int, int, int]]],
    global_locks: dict[tuple[int, int], set[int]],
) -> None:
    del global_locks
    for root in roots:
        archive_files: list[Path] = []
        archive_metrics: list[TreeMetrics] = []
        unlinked_dirs_bytes = 0
        unlinked_dirs_count = 0

        for entry, rel_label in _collect_conda_pkg_entries(root):
            name = entry.name
            if name in ("urls.txt", "urls", ".gitignore", "cache"):
                if name == "cache" and entry.is_dir():
                    cm = measure_path(entry)
                    if cm.physical_bytes > 0:
                        _register_item(
                            CacheItem(
                                ecosystem="conda",
                                item_id=f"conda:repodata:{entry}",
                                label=f"{root.parent.name}/pkgs/cache (repodata)",
                                path=str(entry),
                                kind="repodata_cache",
                                safety="safe",
                                logical_bytes=cm.logical_bytes,
                                physical_bytes=cm.physical_bytes,
                                reclaimable_bytes=cm.reclaimable_bytes,
                                file_count=cm.file_count,
                                mtime=cm.latest_mtime,
                                atime=cm.latest_atime,
                                notes="Cached Conda channel repodata JSON/solv indexes",
                            ),
                            cm,
                            items,
                            item_inodes,
                        )
                continue

            if name == ".trash" or name.endswith(".tmp") or name.startswith(".tmp"):
                tm = measure_path(entry)
                if tm.file_count > 0 or tm.logical_bytes > 0:
                    _register_item(
                        CacheItem(
                            ecosystem="conda",
                            item_id=f"conda:trash:{entry}",
                            label=f"conda/{rel_label}",
                            path=str(entry),
                            kind="temp_dir",
                            safety="safe",
                            logical_bytes=tm.logical_bytes,
                            physical_bytes=tm.physical_bytes,
                            reclaimable_bytes=tm.reclaimable_bytes,
                            file_count=tm.file_count,
                            mtime=tm.latest_mtime,
                            atime=tm.latest_atime,
                        ),
                        tm,
                        items,
                        item_inodes,
                    )
                continue

            if name.endswith((".conda", ".tar.bz2")) and entry.is_file():
                am = measure_path(entry)
                archive_files.append(entry)
                archive_metrics.append(am)
                _register_item(
                    CacheItem(
                        ecosystem="conda",
                        item_id=f"conda:archive:{entry}",
                        label=f"conda archive/{name}",
                        path=str(entry),
                        kind="pkg_archive",
                        safety="safe",
                        logical_bytes=am.logical_bytes,
                        physical_bytes=am.physical_bytes,
                        reclaimable_bytes=am.reclaimable_bytes,
                        file_count=1,
                        mtime=am.latest_mtime,
                        atime=am.latest_atime,
                        notes="Compressed Conda tarball not linked to any live environment",
                    ),
                    am,
                    items,
                    item_inodes,
                )
                continue

            if entry.is_dir():
                dm = measure_path(entry)
                if dm.logical_bytes == 0 and dm.file_count == 0:
                    continue
                # Key hardlink insight:
                # If `dm.shared_hardlink_files == 0`, NO file inside this extracted package dir is
                # hardlinked into any active `envs/*` directory -> 100% physically reclaimable!
                # If `dm.reclaimable_bytes == 0`, every file is shared with a live conda env -> 0 physical savings!
                if dm.shared_hardlink_files == 0 and dm.reclaimable_bytes > 0:
                    unlinked_dirs_count += 1
                    unlinked_dirs_bytes += dm.reclaimable_bytes
                    safety = "cache"
                    note = "Unlinked from all active conda envs (100% physical space reclaimable)"
                elif dm.reclaimable_bytes == 0:
                    safety = "caution"
                    note = "Hardlinked into active conda env(s); deleting frees 0 physical bytes"
                else:
                    safety = "cache"
                    note = (
                        f"Partially shared via hardlinks "
                        f"({format_size(dm.reclaimable_bytes)} true physical reclaimable)"
                    )

                _register_item(
                    CacheItem(
                        ecosystem="conda",
                        item_id=f"conda:pkgdir:{entry}",
                        label=f"conda/{name}",
                        path=str(entry),
                        kind="pkg_dir",
                        safety=safety,
                        logical_bytes=dm.logical_bytes,
                        physical_bytes=dm.physical_bytes,
                        reclaimable_bytes=dm.reclaimable_bytes,
                        file_count=dm.file_count,
                        mtime=dm.latest_mtime,
                        atime=dm.latest_atime,
                        shared_hardlinks=dm.shared_hardlink_files,
                        notes=note,
                    ),
                    dm,
                    items,
                    item_inodes,
                )

        if archive_files:
            merged_arch = _merge_metrics(archive_metrics)
            findings.append(
                AuditFinding(
                    severity="info",
                    code="CONDA_LEFTOVER_ARCHIVES",
                    ecosystem="conda",
                    title=(
                        f"{len(archive_files)} leftover `.conda`/`.tar.bz2` archive(s) in {root} "
                        f"({format_size(merged_arch.reclaimable_bytes)} zero-risk reclaimable)"
                    ),
                    path=str(root),
                    reclaimable_bytes=merged_arch.reclaimable_bytes,
                    recommendation=(
                        "Run `weightsweep clean --target conda --safe-only --apply` to remove tarballs safely."
                    ),
                )
            )
        if unlinked_dirs_count > 0:
            findings.append(
                AuditFinding(
                    severity="info",
                    code="CONDA_UNLINKED_PACKAGES",
                    ecosystem="conda",
                    title=(
                        f"{unlinked_dirs_count} unlinked extracted Conda package(s) in {root} "
                        f"({format_size(unlinked_dirs_bytes)} true physical reclaimable)"
                    ),
                    path=str(root),
                    reclaimable_bytes=unlinked_dirs_bytes,
                    recommendation=(
                        "Prune unused package directories with `weightsweep clean --target conda --older-than 30d`."
                    ),
                )
            )


# ---------------------------------------------------------------------------
# 6. `uv` Cache Hardlink & Symlink-Mode Aware Adapter
# ---------------------------------------------------------------------------


def _scan_uv_cache(
    roots: list[Path],
    items: list[CacheItem],
    findings: list[AuditFinding],
    item_inodes: dict[str, dict[tuple[int, int], tuple[int, int, int]]],
    global_locks: dict[tuple[int, int], set[int]],
    *,
    env: dict[str, str] | None = None,
    home_dir: Path | None = None,
    now_epoch: float,
) -> None:
    del global_locks
    symlink_mode, symlink_reason = detect_uv_symlink_mode(env=env, home_dir=home_dir)
    if symlink_mode:
        findings.append(
            AuditFinding(
                severity="warning",
                code="UV_SYMLINK_MODE_ACTIVE",
                ecosystem="uv",
                title=f"uv symlink link-mode detected ({symlink_reason}); wheel archives protected from auto-delete",
                path=str(roots[0]),
                reclaimable_bytes=0,
                recommendation="Keep `archive-v0` intact or recreate virtualenvs with default `clone`/`hardlink` mode.",
            )
        )

    stale_tmp_count = 0
    stale_tmp_bytes = 0

    for root in roots:
        for entry in _safe_iterdir(root):
            name = entry.name
            if name in ("CACHEDIR.TAG", ".gitignore", ".lock"):
                continue

            if name.startswith(".tmp"):
                tm = measure_path(entry)
                age_sec = max(0.0, now_epoch - tm.latest_mtime) if tm.latest_mtime > 0 else 999999.0
                is_stale = age_sec >= 3600.0
                if is_stale and tm.physical_bytes > 0:
                    stale_tmp_count += 1
                    stale_tmp_bytes += tm.reclaimable_bytes
                _register_item(
                    CacheItem(
                        ecosystem="uv",
                        item_id=f"uv:tmp:{entry}",
                        label=f"uv/{name}",
                        path=str(entry),
                        kind="temp_dir",
                        safety="safe" if is_stale else "caution",
                        logical_bytes=tm.logical_bytes,
                        physical_bytes=tm.physical_bytes,
                        reclaimable_bytes=tm.reclaimable_bytes if is_stale else 0,
                        file_count=tm.file_count,
                        mtime=tm.latest_mtime,
                        atime=tm.latest_atime,
                        notes=(
                            "Orphaned uv temporary extraction directory"
                            if is_stale
                            else "Recent uv temp directory (<1h)"
                        ),
                    ),
                    tm,
                    items,
                    item_inodes,
                )
                continue

            # For huge `archive-v0`, inspect per-bucket entry so `--older-than` and `--max-size` LRU work granularly!
            if name.startswith("archive-v") and entry.is_dir():
                for wheel_dir in _safe_iterdir(entry):
                    wm = measure_path(wheel_dir)
                    if wm.logical_bytes == 0 and wm.file_count == 0:
                        continue
                    if symlink_mode:
                        safety = "caution"
                        rec_bytes = 0
                        note = "Protected: uv link-mode=symlink may point active venvs into archive-v0"
                    elif wm.reclaimable_bytes == 0:
                        safety = "caution"
                        rec_bytes = 0
                        note = "Hardlinked into active .venv(s); deleting frees 0 physical bytes"
                    else:
                        safety = "cache"
                        rec_bytes = wm.reclaimable_bytes
                        note = (
                            "Unlinked wheel archive (100% physical space reclaimable)"
                            if wm.shared_hardlink_files == 0
                            else f"Partially hardlinked ({format_size(rec_bytes)} physical reclaimable)"
                        )
                    pkg_hint = _detect_uv_archive_package_label(wheel_dir)
                    lbl = f"uv/{name}/{wheel_dir.name} ({pkg_hint})" if pkg_hint else f"uv/{name}/{wheel_dir.name}"
                    _register_item(
                        CacheItem(
                            ecosystem="uv",
                            item_id=f"uv:archive:{wheel_dir}",
                            label=lbl,
                            path=str(wheel_dir),
                            kind="wheel_archive",
                            safety=safety,
                            logical_bytes=wm.logical_bytes,
                            physical_bytes=wm.physical_bytes,
                            reclaimable_bytes=rec_bytes,
                            file_count=wm.file_count,
                            mtime=wm.latest_mtime,
                            atime=wm.latest_atime,
                            shared_hardlinks=wm.shared_hardlink_files,
                            notes=note,
                        ),
                        wm,
                        items,
                        item_inodes,
                    )
                continue

            em = measure_path(entry)
            if em.logical_bytes == 0 and em.file_count == 0:
                continue
            safety = "caution" if (symlink_mode and name.startswith("wheels-v")) else "cache"
            _register_item(
                CacheItem(
                    ecosystem="uv",
                    item_id=f"uv:bucket:{entry}",
                    label=f"uv/{name}",
                    path=str(entry),
                    kind="cache_dir",
                    safety=safety,
                    logical_bytes=em.logical_bytes,
                    physical_bytes=em.physical_bytes,
                    reclaimable_bytes=0 if safety == "caution" else em.reclaimable_bytes,
                    file_count=em.file_count,
                    mtime=em.latest_mtime,
                    atime=em.latest_atime,
                    shared_hardlinks=em.shared_hardlink_files,
                ),
                em,
                items,
                item_inodes,
            )

    if stale_tmp_count > 0:
        findings.append(
            AuditFinding(
                severity="warning",
                code="UV_ORPHAN_TMP_DIR",
                ecosystem="uv",
                title=(
                    f"{stale_tmp_count} orphaned `.tmp*` directory(ies) in uv cache "
                    f"({format_size(stale_tmp_bytes)} zero-risk reclaimable)"
                ),
                path=str(roots[0]),
                reclaimable_bytes=stale_tmp_bytes,
                recommendation="Run `weightsweep clean --target uv --safe-only --apply` to clean abandoned temp dirs.",
            )
        )


# ---------------------------------------------------------------------------
# 7. Generic Subdirectory Cache Adapter (`pip`, `dev`)
# ---------------------------------------------------------------------------


def _scan_generic_subdirs(
    ecosystem: str,
    roots: list[Path],
    items: list[CacheItem],
    findings: list[AuditFinding],
    item_inodes: dict[str, dict[tuple[int, int], tuple[int, int, int]]],
    global_locks: dict[tuple[int, int], set[int]],
    *,
    now_epoch: float,
) -> None:
    del findings, global_locks
    for root in roots:
        children = [c for c in _safe_iterdir(root) if c.name not in ("CACHEDIR.TAG", ".gitignore")]
        if not children and root.is_file():
            children = [root]
        for entry in children:
            em = measure_path(entry)
            if em.logical_bytes == 0 and em.file_count == 0:
                continue
            is_tmp = entry.name.startswith(".tmp") or entry.name.endswith(".tmp")
            is_stale_tmp = is_tmp and (em.latest_mtime <= 0 or (now_epoch - em.latest_mtime) >= 3600.0)
            _register_item(
                CacheItem(
                    ecosystem=ecosystem,
                    item_id=f"{ecosystem}:{entry}",
                    label=f"{root.name}/{entry.name}",
                    path=str(entry),
                    kind="temp_dir" if is_tmp else "cache_dir",
                    safety="safe" if is_stale_tmp else ("caution" if is_tmp else "cache"),
                    logical_bytes=em.logical_bytes,
                    physical_bytes=em.physical_bytes,
                    reclaimable_bytes=0 if (is_tmp and not is_stale_tmp) else em.reclaimable_bytes,
                    file_count=em.file_count,
                    mtime=em.latest_mtime,
                    atime=em.latest_atime,
                    shared_hardlinks=em.shared_hardlink_files,
                ),
                em,
                items,
                item_inodes,
            )


def _detect_uv_archive_package_label(wheel_dir: Path) -> str | None:
    """Resolve opaque `uv/archive-v0/<hash>` directories to human-readable `<pkg>==<ver>`
    via O(1) top-level `*.dist-info` lookup.
    """
    try:
        with os.scandir(wheel_dir) as it:
            for entry in it:
                if entry.name.endswith(".dist-info"):
                    stem = entry.name[:-10]  # strip '.dist-info'
                    if "-" in stem:
                        pkg, ver = stem.rsplit("-", 1)
                        return f"{pkg}=={ver}"
                    return stem
    except OSError:
        return None
    return None


# ---------------------------------------------------------------------------
# Safe non-throwing directory traversal helpers
# ---------------------------------------------------------------------------


def _safe_iterdir(directory: Path) -> list[Path]:
    try:
        return sorted(directory.iterdir(), key=lambda p: p.name)
    except OSError:
        return []


def _safe_mtime(path: Path) -> float:
    try:
        return os.lstat(path).st_mtime
    except OSError:
        return 0.0


def _safe_rglob_files(directory: Path) -> list[Path]:
    """Iterative non-symlink-following file collector immune to symlink loops and permission errors."""
    out: list[Path] = []
    stack = [str(directory)]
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
                            out.append(Path(entry.path))
                    except OSError:
                        continue
        except OSError:
            continue
    return out


def _safe_walk_entries(directory: Path) -> list[Path]:
    """Return all files and symlinks inside `directory` without following directory symlinks."""
    out: list[Path] = []
    stack = [str(directory)]
    while stack:
        cur = stack.pop()
        try:
            with os.scandir(cur) as it:
                for entry in it:
                    p = Path(entry.path)
                    try:
                        if entry.is_symlink():
                            out.append(p)
                        elif entry.is_dir(follow_symlinks=False):
                            stack.append(entry.path)
                        elif entry.is_file(follow_symlinks=False):
                            out.append(p)
                    except OSError:
                        continue
        except OSError:
            continue
    return out
