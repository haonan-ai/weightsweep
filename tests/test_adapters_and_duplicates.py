"""Unit and integration tests for ecosystem adapters (HuggingFace, Ollama, LM Studio,
PyTorch, Conda, uv/pip) and cross-ecosystem duplicate weight detection.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import time
import unittest
from pathlib import Path

from weightsweep.adapters import discover_ecosystem_roots, parse_targets
from weightsweep.demo import create_demo_sandbox
from weightsweep.engine import run_clean, run_scan


class AdaptersAndDuplicatesTests(unittest.TestCase):
    def test_parse_targets_aliases_and_validation(self) -> None:
        self.assertEqual(
            parse_targets("huggingface,lms,llama.cpp,comfy,mamba,sglang"),
            ["hf", "lmstudio", "llamacpp", "comfyui", "conda", "torch"],
        )
        self.assertEqual(len(parse_targets("all")), 10)
        self.assertEqual(len(parse_targets(None)), 10)
        with self.assertRaises(ValueError):
            parse_targets("hf,nonexistent_ecosystem")

    def test_env_var_root_discovery_overrides(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            hf_dir = base / "custom_hf"
            ol_dir = base / "custom_ollama"
            uv_dir = base / "custom_uv"
            conda_dir = base / "custom_conda_pkgs"
            for d in (hf_dir, ol_dir, uv_dir, conda_dir):
                d.mkdir()
            env = {
                "HF_HOME": str(hf_dir),
                "OLLAMA_MODELS": str(ol_dir),
                "UV_CACHE_DIR": str(uv_dir),
                "CONDA_PKGS_DIRS": str(conda_dir),
            }
            self.assertEqual(discover_ecosystem_roots("hf", env=env, home_dir=base), [hf_dir])
            self.assertEqual(discover_ecosystem_roots("ollama", env=env, home_dir=base), [ol_dir])
            self.assertEqual(discover_ecosystem_roots("uv", env=env, home_dir=base), [uv_dir])
            self.assertEqual(discover_ecosystem_roots("conda", env=env, home_dir=base), [conda_dir])

    def test_demo_sandbox_detects_all_semantic_issues_and_duplicates(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sandbox = create_demo_sandbox(Path(tmp))
            rep, _ = run_scan(custom_roots=[sandbox], detect_locks=False)
            codes = {f.code for f in rep.findings}
            expected_codes = {
                "HF_INCOMPLETE_BLOB",
                "HF_ORPHAN_BLOB",
                "HF_BROKEN_SNAPSHOT_LINK",
                "HF_STALE_REVISION",
                "HF_MULTI_QUANT_VARIANTS",
                "OLLAMA_ORPHAN_BLOB",
                "OLLAMA_PARTIAL_BLOB",
                "LMSTUDIO_PARTIAL_DOWNLOAD",
                "CONDA_LEFTOVER_ARCHIVES",
                "CONDA_UNLINKED_PACKAGES",
                "UV_ORPHAN_TMP_DIR",
                "CROSS_ECO_DUPLICATE",
            }
            self.assertTrue(expected_codes.issubset(codes), f"Missing codes: {expected_codes - codes}")
            self.assertEqual(len(rep.duplicates), 1)
            dup = rep.duplicates[0]
            self.assertEqual(dup.match_type, "exact_sha256")
            self.assertEqual(dup.ecosystems, ["hf", "lmstudio", "ollama"])
            self.assertGreater(dup.redundant_bytes, 900 * 1024)

    def test_huggingface_xet_and_missing_refs_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            hf_root = base / ".cache" / "huggingface"
            (hf_root / "xet" / "logs").mkdir(parents=True)
            (hf_root / "xet" / "logs" / "xet.log").write_bytes(b"log" * 500)
            (hf_root / "xet" / "cas-server" / "chunk-cache").mkdir(parents=True)
            (hf_root / "xet" / "cas-server" / "chunk-cache" / "c1").write_bytes(b"chunk" * 1000)

            # Repo without `refs/` dir: newest snapshot must automatically be preserved as active
            repo = hf_root / "hub" / "models--org--no-refs-model"
            (repo / "blobs").mkdir(parents=True)
            b_old = repo / "blobs" / ("1" * 64)
            b_new = repo / "blobs" / ("2" * 64)
            b_old.write_bytes(b"OLD" * 1000)
            b_new.write_bytes(b"NEW" * 1000)

            s_old = repo / "snapshots" / "rev_old"
            s_new = repo / "snapshots" / "rev_new"
            s_old.mkdir(parents=True)
            s_new.mkdir(parents=True)
            os.symlink(f"../../blobs/{'1' * 64}", s_old / "w.bin")
            os.symlink(f"../../blobs/{'2' * 64}", s_new / "w.bin")
            now = time.time()
            os.utime(s_old, (now - 86400, now - 86400))
            os.utime(s_new, (now, now))

            rep, _ = run_scan(targets="hf", custom_roots=[base], detect_locks=False)
            kinds = {i.kind for i in rep.items}
            self.assertIn("log", kinds)
            self.assertIn("xet_cache", kinds)
            self.assertIn("old_revision", kinds)
            # Clean safe-only must keep rev_new and b_new intact while removing rev_old and b_old
            run_clean(targets="hf", custom_roots=[base], safe_only=True, apply=True, detect_locks=False)
            self.assertTrue(s_new.exists())
            self.assertTrue(b_new.exists())
            self.assertFalse(s_old.exists())
            self.assertFalse(b_old.exists())

    def test_ollama_shared_base_layer_preserved_when_single_tag_deleted(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            ol = base / ".ollama" / "models"
            blobs = ol / "blobs"
            blobs.mkdir(parents=True)

            shared_data = b"SHARED_4GB_BASE_LAYER" * 4000
            shared_sha = hashlib.sha256(shared_data).hexdigest()
            shared_blob = blobs / f"sha256-{shared_sha}"
            shared_blob.write_bytes(shared_data)

            c1_data = b'{"tag":"base"}'
            c1_sha = hashlib.sha256(c1_data).hexdigest()
            (blobs / f"sha256-{c1_sha}").write_bytes(c1_data)

            c2_data = b'{"tag":"custom"}' * 100
            c2_sha = hashlib.sha256(c2_data).hexdigest()
            c2_blob = blobs / f"sha256-{c2_sha}"
            c2_blob.write_bytes(c2_data)

            m_base = ol / "manifests" / "registry.ollama.ai" / "library" / "llama3.2" / "3b"
            m_cust = ol / "manifests" / "registry.ollama.ai" / "library" / "custom-llama" / "latest"
            m_base.parent.mkdir(parents=True)
            m_cust.parent.mkdir(parents=True)

            m_base.write_text(
                json.dumps(
                    {
                        "config": {"digest": f"sha256:{c1_sha}"},
                        "layers": [
                            {"digest": f"sha256:{shared_sha}"},
                            {"digest": "sha256:0000missingblobdigest"},
                        ],
                    }
                ),
                encoding="utf-8",
            )
            m_cust.write_text(
                json.dumps(
                    {
                        "config": {"digest": f"sha256:{c2_sha}"},
                        "layers": [{"digest": f"sha256:{shared_sha}"}],
                    }
                ),
                encoding="utf-8",
            )
            old_ts = time.time() - 60 * 86400
            os.utime(m_cust, (old_ts, old_ts))
            os.utime(c2_blob, (old_ts, old_ts))
            os.utime(shared_blob, (old_ts, old_ts))

            rep, _ = run_scan(targets="ollama", custom_roots=[base], detect_locks=False)
            self.assertTrue(any(f.code == "OLLAMA_MISSING_BLOB" for f in rep.findings))

            # Prune custom-llama while keeping llama3.2:3b -> shared_blob MUST survive!
            run_clean(
                targets="ollama",
                custom_roots=[base],
                all_cache=True,
                extra_keep_patterns=["llama3.2:3b"],
                apply=True,
                detect_locks=False,
            )
            self.assertFalse(m_cust.exists())
            self.assertFalse(c2_blob.exists())
            self.assertTrue(m_base.exists())
            self.assertTrue(shared_blob.exists())

    def test_ollama_corrupt_manifest_downgrades_orphan_blobs_to_caution(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            ol = base / ".ollama" / "models"
            blob = ol / "blobs" / f"sha256-{'a' * 64}"
            blob.parent.mkdir(parents=True)
            blob.write_bytes(b"PRECIOUS_WEIGHTS" * 500)

            bad_manifest = ol / "manifests" / "registry.ollama.ai" / "library" / "broken" / "latest"
            bad_manifest.parent.mkdir(parents=True)
            bad_manifest.write_text("{broken json!!!", encoding="utf-8")

            rep, _ = run_scan(targets="ollama", custom_roots=[base], detect_locks=False)
            self.assertTrue(any(f.code == "OLLAMA_CORRUPT_MANIFEST" for f in rep.findings))
            self.assertEqual(rep.items[0].safety, "caution")

            # Safe cleanup MUST NOT delete the blob when a manifest is corrupt
            clean_rep = run_clean(targets="ollama", custom_roots=[base], safe_only=True, apply=True, detect_locks=False)
            self.assertEqual(clean_rep.freed_physical_bytes, 0)
            self.assertTrue(blob.exists())

    def test_uv_recent_tmp_dir_protected_while_stale_tmp_cleaned(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            uv = base / ".cache" / "uv"
            recent_tmp = uv / ".tmpLiveInstall"
            stale_tmp = uv / ".tmpAbandonedYesterday"
            recent_tmp.mkdir(parents=True)
            stale_tmp.mkdir(parents=True)
            (recent_tmp / "w.whl").write_bytes(b"LIVE" * 500)
            (stale_tmp / "w.whl").write_bytes(b"OLD" * 500)

            now = time.time()
            os.utime(stale_tmp / "w.whl", (now - 7200, now - 7200))
            os.utime(stale_tmp, (now - 7200, now - 7200))

            run_clean(targets="uv", custom_roots=[base], safe_only=True, apply=True, now_epoch=now, detect_locks=False)
            self.assertTrue(recent_tmp.exists())
            self.assertFalse(stale_tmp.exists())

    def test_cross_ecosystem_family_overlap_without_identical_bytes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            # HF FP16 safetensors vs LM Studio Q4_K_M GGUF (same Llama-3.1-8B-Instruct family)
            hf_repo = base / ".cache" / "huggingface" / "hub" / "models--meta-llama--Meta-Llama-3.1-8B-Instruct"
            (hf_repo / "blobs").mkdir(parents=True)
            (hf_repo / "refs").mkdir(parents=True)
            (hf_repo / "refs" / "main").write_text("rev1\n", encoding="utf-8")
            b1 = hf_repo / "blobs" / ("f" * 64)
            b1.write_bytes(b"FP16_SAFETENSORS" * 6000)
            (hf_repo / "snapshots" / "rev1").mkdir(parents=True)
            os.symlink(f"../../blobs/{'f' * 64}", hf_repo / "snapshots" / "rev1" / "model.safetensors")

            lms_f = (
                base
                / ".lmstudio"
                / "models"
                / "lmstudio-community"
                / "Meta-Llama-3.1-8B-Instruct-GGUF"
                / "Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf"
            )
            lms_f.parent.mkdir(parents=True)
            lms_f.write_bytes(b"Q4_GGUF_DIFFERENT_BYTES" * 3500)

            rep, _ = run_scan(custom_roots=[base], detect_locks=False)
            self.assertEqual(len(rep.duplicates), 1)
            self.assertEqual(rep.duplicates[0].match_type, "family_overlap")
            self.assertEqual(rep.duplicates[0].key, "llama-3.1-8b-instruct")
            self.assertEqual(rep.duplicates[0].ecosystems, ["hf", "lmstudio"])

    def test_torch_checkpoint_partial_and_model_scanning(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            ckpts = base / ".cache" / "torch" / "hub" / "checkpoints"
            ckpts.mkdir(parents=True)
            (ckpts / "resnet50-0676ba61.pth").write_bytes(b"PT_WEIGHTS" * 2000)
            (ckpts / "download.pth.partial").write_bytes(b"PART" * 1000)

            rep, _ = run_scan(targets="torch", custom_roots=[base], detect_locks=False)
            self.assertEqual(len(rep.items), 2)
            self.assertTrue(any(f.code == "TORCH_PARTIAL_CACHE" for f in rep.findings))

    def test_llamacpp_and_comfyui_adapters_with_cross_tool_duplicates(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            # 1. llama.cpp cache with GGUF + .etag sidecar + interrupted .downloadInProgress
            llama_dir = base / ".cache" / "llama.cpp"
            llama_dir.mkdir(parents=True)
            shared_gguf = b"GGUF\x00\x00\x00\x03Flux-Dev-Q4_K_M" + (b"\x5a\xa5" * 40000)
            (llama_dir / "flux-dev-Q4_K_M.gguf").write_bytes(shared_gguf)
            (llama_dir / "flux-dev-Q4_K_M.gguf.etag").write_text('"abc123"\n', encoding="utf-8")
            (llama_dir / "qwen3-32b-Q4_K_M.gguf.downloadInProgress").write_bytes(b"PARTIAL" * 1000)

            # 2. ComfyUI models + extra_model_paths.yaml pointing to an external shared dir
            comfy_root = base / "ComfyUI"
            (comfy_root / "models" / "checkpoints").mkdir(parents=True)
            (comfy_root / "models" / "loras").mkdir(parents=True)
            (comfy_root / "models" / "checkpoints" / "flux-dev-Q4_K_M.gguf").write_bytes(shared_gguf)
            (comfy_root / "models" / "loras" / "style_v1.safetensors.part").write_bytes(b"PART" * 500)

            ext_shared = base / "shared_comfy_weights"
            (ext_shared / "vae").mkdir(parents=True)
            (ext_shared / "vae" / "ae.safetensors").write_bytes(b"VAE_WEIGHTS" * 10000)
            (comfy_root / "extra_model_paths.yaml").write_text(
                f"shared:\n  base_path: {ext_shared}\n  vae: vae\n",
                encoding="utf-8",
            )

            rep, _ = run_scan(targets="llamacpp,comfyui", custom_roots=[base], detect_locks=False)
            codes = {f.code for f in rep.findings}
            self.assertIn("LLAMACPP_PARTIAL_DOWNLOAD", codes)
            self.assertIn("COMFYUI_PARTIAL_DOWNLOAD", codes)
            self.assertIn("CROSS_ECO_DUPLICATE", codes)
            self.assertEqual(len(rep.duplicates), 1)
            self.assertEqual(rep.duplicates[0].match_type, "exact_sha256")
            self.assertEqual(rep.duplicates[0].ecosystems, ["comfyui", "llamacpp"])
            # Verify extra_model_paths.yaml vae model was discovered
            self.assertTrue(any("ae.safetensors" in it.label for it in rep.items))
            # Safe clean removes both partial downloads while preserving intact weights
            run_clean(targets="llamacpp,comfyui", custom_roots=[base], safe_only=True, apply=True, detect_locks=False)
            self.assertFalse((llama_dir / "qwen3-32b-Q4_K_M.gguf.downloadInProgress").exists())
            self.assertFalse((comfy_root / "models" / "loras" / "style_v1.safetensors.part").exists())
            self.assertTrue((llama_dir / "flux-dev-Q4_K_M.gguf").exists())

    def test_torch_jit_caches_grouped_and_env_overrides(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            triton_dir = base / ".triton" / "cache" / "kernel_hash_001"
            nv_dir = base / ".nv" / "ComputeCache" / "a" / "b"
            sglang_dir = base / ".cache" / "sglang" / "jit"
            for d in (triton_dir, nv_dir, sglang_dir):
                d.mkdir(parents=True)
                (d / "kernel.cubin").write_bytes(b"CUBIN" * 2000)

            rep, _ = run_scan(targets="torch", custom_roots=[base], detect_locks=False)
            labels = {it.label for it in rep.items}
            self.assertIn("triton/cache (JIT kernels)", labels)
            self.assertIn("nv/ComputeCache (CUDA PTX JIT)", labels)
            self.assertIn("sglang (compiled kernel/asset cache)", labels)
            self.assertTrue(all(it.kind == "jit_cache" for it in rep.items))

    def test_conda_nested_https_mirror_archives_and_hardlinks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            mirror_sub = (
                base
                / "miniforge3"
                / "pkgs"
                / "https"
                / "mirrors.ustc.edu.cn"
                / "anaconda"
                / "cloud"
                / "conda-forge"
                / "linux-64"
            )
            mirror_sub.mkdir(parents=True)
            tarball = mirror_sub / "scipy-1.15.0-py312_0.conda"
            tarball.write_bytes(b"CONDA_TAR" * 2000)
            unlinked_pkg = mirror_sub / "oldpkg-1.0-0"
            (unlinked_pkg / "info").mkdir(parents=True)
            (unlinked_pkg / "lib.so").write_bytes(b"UNLINKED" * 2000)

            linked_pkg = mirror_sub / "activepkg-2.0-0"
            (linked_pkg / "info").mkdir(parents=True)
            linked_file = linked_pkg / "active.so"
            linked_file.write_bytes(b"ACTIVE" * 2000)
            env_dir = base / "miniforge3" / "envs" / "work"
            env_dir.mkdir(parents=True)
            os.link(linked_file, env_dir / "active.so")

            rep, _ = run_scan(targets="conda", custom_roots=[base], detect_locks=False)
            codes = {f.code for f in rep.findings}
            self.assertIn("CONDA_LEFTOVER_ARCHIVES", codes)
            self.assertIn("CONDA_UNLINKED_PACKAGES", codes)
            # Active hardlinked pkg must have reclaimable_bytes == 0, unlinked > 0
            by_label = {it.label: it for it in rep.items}
            self.assertEqual(by_label["conda/activepkg-2.0-0"].reclaimable_bytes, 0)
            self.assertGreater(by_label["conda/oldpkg-1.0-0"].reclaimable_bytes, 0)

    def test_uv_archive_dist_info_human_readable_label(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            whl = base / ".cache" / "uv" / "archive-v0" / "abc123hash"
            (whl / "torch-2.10.0+cu128.dist-info").mkdir(parents=True)
            (whl / "torch-2.10.0+cu128.dist-info" / "METADATA").write_text("Name: torch\n", encoding="utf-8")
            (whl / "libtorch.so").write_bytes(b"TORCH" * 2000)

            rep, _ = run_scan(targets="uv", custom_roots=[base], detect_locks=False)
            self.assertEqual(len(rep.items), 1)
            self.assertEqual(rep.items[0].label, "uv/archive-v0/abc123hash (torch==2.10.0+cu128)")

    def test_partial_fingerprint_rejects_same_size_non_duplicate_weights(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            lms_f = base / ".lmstudio" / "models" / "org" / "a.gguf"
            llama_f = base / ".cache" / "llama.cpp" / "b.gguf"
            lms_f.parent.mkdir(parents=True)
            llama_f.parent.mkdir(parents=True)
            # Exact same byte size (100 KB), different contents -> must NOT be flagged as duplicate
            lms_f.write_bytes(b"A" * (100 * 1024))
            llama_f.write_bytes(b"B" * (100 * 1024))

            rep, _ = run_scan(targets="lmstudio,llamacpp", custom_roots=[base], detect_locks=False)
            self.assertEqual(rep.duplicates, [])

    def test_v030_bun_pnpm_go_kagglehub_and_markdown_output(self) -> None:
        import io
        from contextlib import redirect_stdout

        from weightsweep.cli import main as cli_main

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            bun_pkg = base / ".bun" / "install" / "cache" / "esbuild@0.25"
            bun_pkg.mkdir(parents=True)
            (bun_pkg / "bin.dat").write_bytes(b"BUN" * 4000)

            pnpm_obj = base / ".local" / "share" / "pnpm" / "store" / "v3" / "files" / "aa"
            pnpm_obj.mkdir(parents=True)
            pnpm_file = pnpm_obj / "pkg.bin"
            pnpm_file.write_bytes(b"PNPM" * 4000)
            proj_nm = base / "proj" / "node_modules"
            proj_nm.mkdir(parents=True)
            os.link(pnpm_file, proj_nm / "pkg.bin")

            go_cache = base / ".cache" / "go-build" / "ab"
            go_cache.mkdir(parents=True)
            (go_cache / "obj.a").write_bytes(b"GO" * 4000)

            kag = base / ".cache" / "kagglehub" / "models" / "gemma"
            kag.mkdir(parents=True)
            (kag / "weights.safetensors").write_bytes(b"KG" * 4000)

            rep, _ = run_scan(targets="dev,kagglehub", custom_roots=[base], detect_locks=False)
            ecos = {it.ecosystem for it in rep.items}
            self.assertIn("dev", ecos)
            self.assertIn("torch", ecos)
            # pnpm hardlinked file must be recognized as shared (reclaimable_bytes == 0 for v3)
            pnpm_items = [it for it in rep.items if "store" in it.path]
            self.assertTrue(pnpm_items)
            self.assertEqual(pnpm_items[0].reclaimable_bytes, 0)

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main(["scan", "--root", str(base), "--target", "dev,kagglehub", "--markdown"])
            self.assertEqual(rc, 0)
            from weightsweep import __version__ as ws_ver

            md = buf.getvalue()
            self.assertIn(f"## weightsweep v{ws_ver} Storage Audit Report", md)
            self.assertIn("| Ecosystem | Items | Physical |", md)

    def test_v040_cupy_jax_mise_deno_gradle_maven_caches(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            for rel, payload in (
                (".cache/cupy/kernel_abc.cubin", b"CUPY" * 3000),
                (".cache/jax/jit_xyz.bin", b"JAX" * 3000),
                (".cache/mise/python-3.13.tar.gz", b"MISE" * 3000),
                (".cache/deno/deps/https/mod.js", b"DENO" * 3000),
                (".gradle/caches/modules-2/lib.jar", b"GRAD" * 3000),
                (".m2/repository/org/example/a.jar", b"MVN" * 3000),
            ):
                p = base / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(payload)

            rep, _ = run_scan(targets="cupy,jax,mise,deno,gradle,maven", custom_roots=[base], detect_locks=False)
            paths = " ".join(it.path for it in rep.items)
            for expected in ("cupy", "jax", "mise", "deno", ".gradle", ".m2"):
                self.assertIn(expected, paths)
            jit_items = [it for it in rep.items if it.kind == "jit_cache"]
            self.assertGreaterEqual(len(jit_items), 2)

    def test_v050_compiler_and_build_caches(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            for rel, payload in (
                (".cache/ccache/obj1.o", b"CC" * 2000),
                (".cache/sccache/obj2.o", b"SC" * 2000),
                (".cache/pre-commit/repo1/hook", b"PC" * 2000),
                (".cache/bazel/_bazel_user/cache.bin", b"BZ" * 2000),
                (".cache/zig/o/mod.o", b"ZG" * 2000),
                (".nuget/packages/pkg/1.0/a.nupkg", b"NG" * 2000),
            ):
                p = base / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(payload)

            rep, _ = run_scan(
                targets="ccache,sccache,pre-commit,bazel,zig,nuget",
                custom_roots=[base],
                detect_locks=False,
            )
            paths = " ".join(it.path for it in rep.items)
            for expected in ("ccache", "sccache", "pre-commit", "bazel", "zig", ".nuget"):
                self.assertIn(expected, paths)


if __name__ == "__main__":
    unittest.main()
