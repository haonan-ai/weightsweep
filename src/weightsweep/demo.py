"""Zero-touch sandbox fixture builder for `weightsweep demo` and clean-room QuickStart."""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path


def _write_blob(path: Path, payload: bytes, *, mtime: float | None = None) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    if mtime is not None:
        os.utime(path, (mtime, mtime))
    return hashlib.sha256(payload).hexdigest()


def create_demo_sandbox(base_dir: Path) -> Path:
    """Populate `base_dir` with a realistic multi-ecosystem cache containing orphans, partials,
    multi-quantization GGUFs, cross-ecosystem SHA-256 duplicates, and Conda/uv hardlinks.
    """
    base_dir.mkdir(parents=True, exist_ok=True)
    now = time.time()
    old_45d = now - 45 * 86400
    old_10d = now - 10 * 86400

    # Shared deterministic weight payload (512 KB) stored in HF, Ollama, and LM Studio
    shared_q4_payload = b"GGUF\x00\x00\x00\x03Qwen2.5-7B-Instruct-Q4_K_M" + (b"\x42\x99\x13\x37" * (128 * 1024))
    shared_q4_sha = hashlib.sha256(shared_q4_payload).hexdigest()

    q8_payload = b"GGUF\x00\x00\x00\x03Qwen2.5-7B-Instruct-Q8_0" + (b"\x10\x20\x30\x40" * (160 * 1024))
    q8_sha = hashlib.sha256(q8_payload).hexdigest()

    old_rev_payload = b"GGUF_OLD_REV_V1_WEIGHTS" + (b"\xaa\xbb" * (96 * 1024))
    old_rev_sha = hashlib.sha256(old_rev_payload).hexdigest()

    hf_orphan_payload = b"HF_UNREFERENCED_ORPHAN_BLOB_5145" + (b"\xee\xff" * (110 * 1024))
    hf_orphan_sha = hashlib.sha256(hf_orphan_payload).hexdigest()

    # 1. HuggingFace Hub layout
    hf_repo = base_dir / ".cache" / "huggingface" / "hub" / "models--Qwen--Qwen2.5-7B-Instruct-GGUF"
    blobs = hf_repo / "blobs"
    snaps = hf_repo / "snapshots"
    refs = hf_repo / "refs"
    refs.mkdir(parents=True, exist_ok=True)

    rev_main = "9f8e7d6c5b4a3210fedcba9876543210abcdef12"
    rev_old = "1111222233334444555566667777888899990000"
    (refs / "main").write_text(rev_main + "\n", encoding="utf-8")

    _write_blob(blobs / shared_q4_sha, shared_q4_payload, mtime=old_10d)
    _write_blob(blobs / q8_sha, q8_payload, mtime=old_10d)
    _write_blob(blobs / old_rev_sha, old_rev_payload, mtime=old_45d)
    _write_blob(blobs / hf_orphan_sha, hf_orphan_payload, mtime=old_45d)
    _write_blob(blobs / f"{'c' * 64}.incomplete", b"PARTIAL_HF_SHARD" * 8192, mtime=old_10d)

    snap_main = snaps / rev_main
    snap_main.mkdir(parents=True, exist_ok=True)
    q4_link = snap_main / "qwen2.5-7b-instruct-q4_k_m.gguf"
    q8_link = snap_main / "qwen2.5-7b-instruct-q8_0.gguf"
    broken_link = snap_main / "missing-shard.safetensors"
    for lnk in (q4_link, q8_link, broken_link):
        if os.path.lexists(lnk):
            os.unlink(lnk)
    os.symlink(f"../../blobs/{shared_q4_sha}", q4_link)
    os.symlink(f"../../blobs/{q8_sha}", q8_link)
    os.symlink("../../blobs/deadbeef0000missingblob", broken_link)

    snap_old = snaps / rev_old
    snap_old.mkdir(parents=True, exist_ok=True)
    old_link = snap_old / "qwen2.5-7b-instruct-v1-q4_0.gguf"
    if os.path.lexists(old_link):
        os.unlink(old_link)
    os.symlink(f"../../blobs/{old_rev_sha}", old_link)
    os.utime(snap_old, (old_45d, old_45d))

    # 2. Ollama layout (shared Q4 blob + live 21GB-style orphan blob + -partial shard)
    ollama_root = base_dir / ".ollama" / "models"
    ollama_blobs = ollama_root / "blobs"
    cfg_payload = b'{"model_format":"gguf","model_family":"qwen2","model_type":"7B"}'
    cfg_sha = _write_blob(
        ollama_blobs / f"sha256-{hashlib.sha256(cfg_payload).hexdigest()}",
        cfg_payload,
        mtime=old_10d,
    )
    _write_blob(ollama_blobs / f"sha256-{shared_q4_sha}", shared_q4_payload, mtime=old_10d)

    ollama_orphan_payload = b"OLLAMA_ORPHAN_BLOB_18595" + (b"\x77\x88" * (180 * 1024))
    ollama_orphan_sha = hashlib.sha256(ollama_orphan_payload).hexdigest()
    _write_blob(ollama_blobs / f"sha256-{ollama_orphan_sha}", ollama_orphan_payload, mtime=old_45d)
    _write_blob(ollama_blobs / f"sha256-{'d' * 64}-partial", b"OLLAMA_PARTIAL" * 6000, mtime=old_10d)

    manifest_file = ollama_root / "manifests" / "registry.ollama.ai" / "library" / "qwen2.5" / "7b"
    manifest_file.parent.mkdir(parents=True, exist_ok=True)
    manifest_file.write_text(
        json.dumps(
            {
                "schemaVersion": 2,
                "mediaType": "application/vnd.docker.distribution.manifest.v2+json",
                "config": {
                    "mediaType": "application/vnd.docker.container.image.v1+json",
                    "digest": f"sha256:{cfg_sha}",
                    "size": len(cfg_payload),
                },
                "layers": [
                    {
                        "mediaType": "application/vnd.ollama.image.model",
                        "digest": f"sha256:{shared_q4_sha}",
                        "size": len(shared_q4_payload),
                    }
                ],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # 3. LM Studio layout (exact binary duplicate GGUF + interrupted .part download)
    lms_dir = base_dir / ".lmstudio" / "models" / "Qwen" / "Qwen2.5-7B-Instruct-GGUF"
    _write_blob(lms_dir / "Qwen2.5-7B-Instruct-Q4_K_M.gguf", shared_q4_payload, mtime=old_10d)
    _write_blob(lms_dir / "Llama-3.3-70B-Q4_K_M.gguf.part", b"LMS_PARTIAL" * 7000, mtime=old_10d)

    # 4. Conda pkgs/ + active hardlinked env (`st_nlink == 2`) vs unlinked old pkg (`st_nlink == 1`)
    conda_pkgs = base_dir / "miniforge3" / "pkgs"
    conda_env = base_dir / "miniforge3" / "envs" / "prod" / "lib"
    conda_env.mkdir(parents=True, exist_ok=True)

    _write_blob(conda_pkgs / "pytorch-cuda-12.4-h12345.conda", b"CONDA_ARCHIVE" * 12000, mtime=old_45d)
    unlinked_file = conda_pkgs / "cudatoolkit-11.8-old_0" / "lib" / "libcudart.so"
    _write_blob(unlinked_file, b"OLD_UNLINKED_CUDA_SO" * 10000, mtime=old_45d)
    os.utime(unlinked_file.parent.parent, (old_45d, old_45d))

    linked_src = conda_pkgs / "numpy-2.2.0-py312_0" / "lib" / "libnumpy_core.so"
    _write_blob(linked_src, b"ACTIVE_HARDLINKED_NUMPY_SO" * 10000, mtime=old_10d)
    linked_dst = conda_env / "libnumpy_core.so"
    if not linked_dst.exists():
        try:
            os.link(linked_src, linked_dst)
        except OSError:
            pass

    # 5. uv cache layout (orphaned `.tmp*` extraction dir + unlinked wheel archive)
    uv_root = base_dir / ".cache" / "uv"
    stale_tmp = uv_root / ".tmpStaleBuild99"
    _write_blob(stale_tmp / "partial_wheel.whl", b"UV_STALE_TMP" * 8000, mtime=old_10d)
    os.utime(stale_tmp, (old_10d, old_10d))
    _write_blob(
        uv_root / "archive-v0" / "whl-transformers-4.46" / "model.py",
        b"TRANSFORMERS_CACHE" * 6000,
        mtime=old_45d,
    )

    return base_dir
