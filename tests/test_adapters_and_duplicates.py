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
        self.assertEqual(parse_targets("huggingface,lms,mamba,pytorch"), ["hf", "lmstudio", "conda", "torch"])
        self.assertEqual(len(parse_targets("all")), 8)
        self.assertEqual(len(parse_targets(None)), 8)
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


if __name__ == "__main__":
    unittest.main()
