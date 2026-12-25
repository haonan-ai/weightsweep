"""Stateful multi-command sequence tests: dry-run zero-side-effect invariant,
persistent keep.toml whitelist updates, LRU --max-size budget eviction, and
SHA-256 verified quarantine + restore rollback (including tamper detection).
"""

from __future__ import annotations

import io
import json
import os
import tempfile
import time
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from weightsweep.cli import main
from weightsweep.demo import create_demo_sandbox
from weightsweep.duplicates import compute_sha256


def _snapshot_tree(root: Path) -> dict[str, tuple[str, int]]:
    snap: dict[str, tuple[str, int]] = {}
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames.sort()
        filenames.sort()
        for name in [*dirnames, *filenames]:
            p = Path(dirpath) / name
            rel = str(p.relative_to(root))
            st = os.lstat(p)
            if os.path.islink(p):
                snap[rel] = (f"link:{os.readlink(p)}", 0)
            elif os.path.isfile(p):
                snap[rel] = ("file", st.st_size)
            else:
                snap[rel] = ("dir", 0)
    return snap


def _run_cli(args: list[str], *, env: dict[str, str] | None = None) -> tuple[int, str, str]:
    out_buf = io.StringIO()
    err_buf = io.StringIO()
    old_env = os.environ.copy()
    try:
        if env is not None:
            os.environ.update(env)
        with redirect_stdout(out_buf), redirect_stderr(err_buf):
            code = main(args)
    finally:
        if env is not None:
            os.environ.clear()
            os.environ.update(old_env)
    return code, out_buf.getvalue(), err_buf.getvalue()


class CleanStatefulAndRestoreTests(unittest.TestCase):
    def test_dry_run_strict_zero_side_effects_across_all_policies(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sandbox = create_demo_sandbox(Path(tmp) / "sandbox")
            cfg_dir = Path(tmp) / "cfg"
            env = {"WEIGHTSWEEP_CONFIG_DIR": str(cfg_dir)}
            before = _snapshot_tree(sandbox)

            for extra_flags in (
                ["--safe-only"],
                ["--older-than", "1d"],
                ["--max-size", "10K"],
                ["--all-cache"],
            ):
                code, out, _err = _run_cli(
                    ["clean", "--root", str(sandbox), *extra_flags, "--json"],
                    env=env,
                )
                self.assertEqual(code, 0)
                payload = json.loads(out)
                self.assertTrue(payload["dry_run"])
                self.assertEqual(payload["freed_physical_bytes"], 0)
                self.assertGreater(payload["total_reclaimable_bytes"], 0)

            after = _snapshot_tree(sandbox)
            self.assertEqual(before, after)

    def test_safe_only_apply_removes_orphans_and_preserves_active_models(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sandbox = create_demo_sandbox(Path(tmp) / "sandbox")
            cfg_dir = Path(tmp) / "cfg"
            env = {"WEIGHTSWEEP_CONFIG_DIR": str(cfg_dir)}

            code, out, _ = _run_cli(["clean", "--root", str(sandbox), "--safe-only", "--apply", "--json"], env=env)
            self.assertEqual(code, 0)
            res = json.loads(out)
            self.assertFalse(res["dry_run"])
            self.assertGreater(res["freed_physical_bytes"], 1024 * 1024)

            # Re-audit: zero warning/error findings should remain!
            acode, aout, _ = _run_cli(["audit", "--root", str(sandbox), "--fail-on-findings", "--json"], env=env)
            self.assertEqual(acode, 0)
            arep = json.loads(aout)
            labels = {i["label"] for i in arep["items"]}
            self.assertIn("Qwen/Qwen2.5-7B-Instruct-GGUF", labels)
            self.assertIn("qwen2.5:7b", labels)
            self.assertIn("conda/numpy-2.2.0-py312_0", labels)

    def test_stateful_keep_whitelist_sequence_preserves_entries_without_clobbering(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sandbox = create_demo_sandbox(Path(tmp) / "sandbox")
            cfg_dir = Path(tmp) / "cfg"
            env = {"WEIGHTSWEEP_CONFIG_DIR": str(cfg_dir)}

            c1, _, _ = _run_cli(["keep", "add", "qwen2.5:7b"], env=env)
            c2, _, _ = _run_cli(["keep", "add", "hf:Qwen/*"], env=env)
            c3, out_dup, _ = _run_cli(["keep", "add", "qwen2.5:7b", "--json"], env=env)
            self.assertEqual((c1, c2, c3), (0, 0, 0))
            self.assertFalse(json.loads(out_dup)["added"])

            _, list_out, _ = _run_cli(["keep", "list", "--json"], env=env)
            self.assertEqual(json.loads(list_out)["patterns"], ["qwen2.5:7b", "hf:Qwen/*"])

            # Clean `--all-cache --apply` must protect whitelisted models while cleaning LM Studio & uv:
            cc, cout, _ = _run_cli(["clean", "--root", str(sandbox), "--all-cache", "--apply", "--json"], env=env)
            self.assertEqual(cc, 0)
            clean_data = json.loads(cout)
            kept_labels = {s["label"] for s in clean_data["skipped_actions"] if s["status"] == "skipped_kept"}
            self.assertIn("qwen2.5:7b", kept_labels)
            self.assertIn("Qwen/Qwen2.5-7B-Instruct-GGUF", kept_labels)

            # Remove first pattern and confirm second pattern is still preserved in keep.toml
            rc, _, _ = _run_cli(["keep", "remove", "qwen2.5:7b"], env=env)
            self.assertEqual(rc, 0)
            _, list_out2, _ = _run_cli(["keep", "list", "--json"], env=env)
            self.assertEqual(json.loads(list_out2)["patterns"], ["hf:Qwen/*"])

    def test_max_size_lru_budget_evicts_oldest_models_first(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            cfg_dir = base / "cfg"
            env = {"WEIGHTSWEEP_CONFIG_DIR": str(cfg_dir)}
            lms = base / "root" / ".lmstudio" / "models" / "org" / "fam"
            lms.mkdir(parents=True)

            now = time.time()
            ages = [("m_60d.gguf", 60), ("m_40d.gguf", 40), ("m_20d.gguf", 20), ("m_2d.gguf", 2)]
            for fname, days in ages:
                f = lms / fname
                f.write_bytes(b"X" * (200 * 1024))
                ts = now - days * 86400
                os.utime(f, (ts, ts))

            # Budget 420 KB out of 800 KB -> must evict 60d and 40d, keeping 20d and 2d!
            code, out, _ = _run_cli(
                ["clean", "--root", str(base / "root"), "--max-size", "420K", "--apply", "--json"],
                env=env,
            )
            self.assertEqual(code, 0)
            res = json.loads(out)
            self.assertLessEqual(res["remaining_physical_bytes"], 420 * 1024)
            self.assertFalse((lms / "m_60d.gguf").exists())
            self.assertFalse((lms / "m_40d.gguf").exists())
            self.assertTrue((lms / "m_20d.gguf").exists())
            self.assertTrue((lms / "m_2d.gguf").exists())

    def test_stateful_quarantine_and_sha256_verified_restore_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            sandbox = create_demo_sandbox(base / "sandbox")
            qdir = base / "quarantine"
            env = {"WEIGHTSWEEP_CONFIG_DIR": str(base / "cfg")}

            before_snap = _snapshot_tree(sandbox)
            orphan_blob = next((sandbox / ".ollama" / "models" / "blobs").glob("sha256-*"))
            # Pick the non-partial orphan or any blob to verify exact content digest post-restore
            sample_files = [
                p for p in (sandbox / ".ollama" / "models" / "blobs").iterdir() if p.is_file()
            ]
            before_hashes = {str(p): compute_sha256(p) for p in sample_files}

            del orphan_blob
            code, out, _ = _run_cli(
                [
                    "clean",
                    "--root",
                    str(sandbox),
                    "--safe-only",
                    "--quarantine",
                    str(qdir),
                    "--apply",
                    "--json",
                ],
                env=env,
            )
            self.assertEqual(code, 0)
            cdata = json.loads(out)
            self.assertIsNotNone(cdata["quarantine_run_id"])

            lcode, lout, _ = _run_cli(["restore", "--list", "--quarantine", str(qdir), "--json"], env=env)
            self.assertEqual(lcode, 0)
            self.assertEqual(len(json.loads(lout)), 1)

            rcode, rout, _ = _run_cli(["restore", "latest", "--quarantine", str(qdir), "--json"], env=env)
            self.assertEqual(rcode, 0)
            self.assertGreater(json.loads(rout)["restored_count"], 5)

            after_snap = _snapshot_tree(sandbox)
            self.assertEqual(before_snap, after_snap)
            for p_str, exp_sha in before_hashes.items():
                self.assertEqual(compute_sha256(Path(p_str)), exp_sha)

    def test_quarantine_tamper_detection_blocks_corrupted_restore(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            root = base / "root"
            qdir = base / "q"
            env = {"WEIGHTSWEEP_CONFIG_DIR": str(base / "cfg")}

            part = root / ".lmstudio" / "models" / "a" / "b" / "partial.gguf.part"
            part.parent.mkdir(parents=True)
            part.write_bytes(b"ORIGINAL_PAYLOAD_BYTES" * 100)

            _run_cli(
                ["clean", "--root", str(root), "--safe-only", "--quarantine", str(qdir), "--apply"],
                env=env,
            )
            self.assertFalse(part.exists())

            # Corrupt the quarantined file on disk
            q_files = [p for p in qdir.rglob("*partial.gguf.part") if p.is_file()]
            self.assertEqual(len(q_files), 1)
            q_files[0].write_bytes(b"CORRUPTED_BYTES!!!")

            rcode, _out, err = _run_cli(["restore", "latest", "--quarantine", str(qdir)], env=env)
            self.assertEqual(rcode, 1)
            self.assertIn("SHA-256 integrity mismatch", err)
            self.assertFalse(part.exists())

    def test_multiple_quarantine_runs_and_collision_guard(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            root = base / "root"
            qdir = base / "q"
            env = {"WEIGHTSWEEP_CONFIG_DIR": str(base / "cfg")}

            f1 = root / ".lmstudio" / "models" / "a" / "one.gguf.part"
            f1.parent.mkdir(parents=True)
            f1.write_bytes(b"ONE" * 200)
            _, out1, _ = _run_cli(
                ["clean", "--root", str(root), "--safe-only", "--quarantine", str(qdir), "--apply", "--json"],
                env=env,
            )
            run1_id = json.loads(out1)["quarantine_run_id"]

            time.sleep(0.02)
            f2 = root / ".lmstudio" / "models" / "a" / "two.gguf.part"
            f2.write_bytes(b"TWO" * 200)
            _, out2, _ = _run_cli(
                ["clean", "--root", str(root), "--safe-only", "--quarantine", str(qdir), "--apply", "--json"],
                env=env,
            )
            run2_id = json.loads(out2)["quarantine_run_id"]
            self.assertNotEqual(run1_id, run2_id)

            # Recreate `f1` so restoring `run1_id` without `--overwrite` must fail safely
            f1.write_bytes(b"NEW_COLLIDING_FILE")
            c_fail, _, err_fail = _run_cli(["restore", run1_id, "--quarantine", str(qdir)], env=env)
            self.assertEqual(c_fail, 1)
            self.assertIn("already exists", err_fail)
            self.assertEqual(f1.read_bytes(), b"NEW_COLLIDING_FILE")

            # With `--overwrite`, `run1_id` restores cleanly while `run2_id` remains untouched
            c_ok, _, _ = _run_cli(["restore", run1_id, "--quarantine", str(qdir), "--overwrite"], env=env)
            self.assertEqual(c_ok, 0)
            self.assertEqual(f1.read_bytes(), b"ONE" * 200)
            self.assertFalse(f2.exists())

            c_ok2, _, _ = _run_cli(["restore", "latest", "--quarantine", str(qdir)], env=env)
            self.assertEqual(c_ok2, 0)
            self.assertEqual(f2.read_bytes(), b"TWO" * 200)

    def test_lru_evicting_full_hf_repo_accounts_for_child_orphan_bytes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            sandbox = create_demo_sandbox(base / "sandbox")
            env = {"WEIGHTSWEEP_CONFIG_DIR": str(base / "cfg")}

            # Evict down to <= 300 KB so whole HF repo + child orphans get selected together
            code, out, _ = _run_cli(
                ["clean", "--root", str(sandbox), "--max-size", "300K", "--apply", "--json"],
                env=env,
            )
            self.assertEqual(code, 0)
            clean_res = json.loads(out)

            # Verify reported remaining_physical_bytes matches a fresh post-clean scan byte-for-byte!
            scode, sout, _ = _run_cli(["scan", "--root", str(sandbox), "--json"], env=env)
            self.assertEqual(scode, 0)
            post_scan = json.loads(sout)
            self.assertEqual(clean_res["remaining_physical_bytes"], post_scan["total_physical_bytes"])
            self.assertLessEqual(post_scan["total_physical_bytes"], 300 * 1024)


if __name__ == "__main__":
    unittest.main()
