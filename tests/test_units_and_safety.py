"""Unit tests for byte/duration parsing, model normalization, hardlink inode math,
circular symlinks, active open-FD lock detection, and uv symlink-mode detection.
"""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

from weightsweep.engine import run_clean, run_scan
from weightsweep.fs_safety import (
    compute_aggregate_inode_totals,
    detect_open_file_locks,
    detect_uv_symlink_mode,
    measure_path,
)
from weightsweep.units import (
    extract_quantization,
    format_age,
    format_size,
    normalize_model_family,
    parse_duration_seconds,
    parse_size,
)


class UnitsAndSafetyTests(unittest.TestCase):
    def test_parse_and_format_sizes(self) -> None:
        self.assertEqual(parse_size("0"), 0)
        self.assertEqual(parse_size("512B"), 512)
        self.assertEqual(parse_size("10K"), 10 * 1024)
        self.assertEqual(parse_size("2.5MB"), int(2.5 * 1024**2))
        self.assertEqual(parse_size("100GiB"), 100 * 1024**3)
        self.assertEqual(parse_size("1T"), 1024**4)
        self.assertEqual(format_size(0), "0 B")
        self.assertEqual(format_size(1536), "1.5 KB")
        self.assertEqual(format_size(-2048), "-2.0 KB")
        with self.assertRaises(ValueError):
            parse_size("not-a-size")
        with self.assertRaises(ValueError):
            parse_size("10XB")

    def test_parse_durations_and_format_age(self) -> None:
        self.assertEqual(parse_duration_seconds("45s"), 45.0)
        self.assertEqual(parse_duration_seconds("10m"), 600.0)
        self.assertEqual(parse_duration_seconds("2h"), 7200.0)
        self.assertEqual(parse_duration_seconds("30d"), 30 * 86400.0)
        self.assertEqual(parse_duration_seconds("2w"), 14 * 86400.0)
        self.assertEqual(parse_duration_seconds("1y"), 365 * 86400.0)
        with self.assertRaises(ValueError):
            parse_duration_seconds("30months")

        ref = 1_700_000_000.0
        self.assertEqual(format_age(0), "unknown")
        self.assertEqual(format_age(ref - 50, now_epoch=ref), "50s")
        self.assertEqual(format_age(ref - 7200, now_epoch=ref), "2h")
        self.assertEqual(format_age(ref - 10 * 86400, now_epoch=ref), "10d")

    def test_quantization_and_model_family_normalization(self) -> None:
        self.assertEqual(extract_quantization("Qwen2.5-7B-Instruct-Q4_K_M.gguf"), "Q4_K_M")
        self.assertEqual(extract_quantization("Llama-3.1-8B-Q8_0.gguf"), "Q8_0")
        self.assertEqual(extract_quantization("model-bf16.safetensors"), "BF16")
        self.assertEqual(extract_quantization("deepseek-iq4_xs.gguf"), "IQ4_XS")
        self.assertIsNone(extract_quantization("config.json"))

        fam_hf = normalize_model_family("meta-llama/Meta-Llama-3.1-8B-Instruct-GGUF")
        fam_ol = normalize_model_family("llama3.1:8b-instruct-q4_K_M")
        fam_lms = normalize_model_family("Meta-Llama-3.1-8B-Instruct-Q8_0.gguf")
        self.assertEqual(fam_hf, "llama-3.1-8b-instruct")
        self.assertEqual(fam_ol, "llama-3.1-8b-instruct")
        self.assertEqual(fam_lms, "llama-3.1-8b-instruct")

    def test_hardlink_external_vs_internal_physical_accounting(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            cache_dir = base / "cache_pkg"
            live_env = base / "live_env"
            cache_dir.mkdir()
            live_env.mkdir()

            ext_shared = cache_dir / "shared.so"
            ext_shared.write_bytes(b"A" * 4096)
            os.link(ext_shared, live_env / "shared.so")

            m_ext = measure_path(cache_dir)
            self.assertEqual(m_ext.logical_bytes, 4096)
            self.assertEqual(m_ext.physical_bytes, 4096)
            self.assertEqual(m_ext.reclaimable_bytes, 0)
            self.assertEqual(m_ext.shared_hardlink_files, 1)

            # Internal hardlink pair: both links live inside `internal_dir`, so deleting `internal_dir` frees all blocks
            internal_dir = base / "internal_only"
            internal_dir.mkdir()
            f1 = internal_dir / "link1.bin"
            f2 = internal_dir / "link2.bin"
            f1.write_bytes(b"B" * 8192)
            os.link(f1, f2)

            m_int = measure_path(internal_dir)
            self.assertEqual(m_int.logical_bytes, 16384)
            self.assertEqual(m_int.physical_bytes, 8192)
            self.assertEqual(m_int.reclaimable_bytes, 8192)
            self.assertEqual(m_int.shared_hardlink_files, 0)

    def test_aggregate_inode_totals_across_two_cache_items(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            d1 = base / "item1"
            d2 = base / "item2"
            d1.mkdir()
            d2.mkdir()
            p1 = d1 / "weight.bin"
            p2 = d2 / "weight.bin"
            p1.write_bytes(b"W" * 10000)
            os.link(p1, p2)

            m1 = measure_path(d1)
            m2 = measure_path(d2)
            # Individually neither frees disk blocks if deleted alone:
            self.assertEqual(m1.reclaimable_bytes, 0)
            self.assertEqual(m2.reclaimable_bytes, 0)
            # Together (`internal_refs == 2 == st_nlink`), deleting both frees the full 10,000 physical bytes once!
            phys, reclaim, shared = compute_aggregate_inode_totals([m1.inodes, m2.inodes])
            self.assertEqual(phys, 10000)
            self.assertEqual(reclaim, 10000)
            self.assertEqual(shared, 0)

    def test_circular_and_broken_symlinks_never_loop(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            os.symlink("b", base / "a")
            os.symlink("a", base / "b")
            os.symlink("self_loop", base / "self_loop")
            sub = base / "sub"
            sub.mkdir()
            os.symlink("..", sub / "parent_cycle")
            (sub / "real.txt").write_bytes(b"ok")

            m = measure_path(base)
            self.assertEqual(m.physical_bytes, 2)
            self.assertGreaterEqual(len(m.broken_symlinks), 3)

    def test_active_open_fd_lock_protects_running_model(self) -> None:
        if not Path("/proc").is_dir():
            self.skipTest("/proc not available on this platform")
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            lms_file = base / ".lmstudio" / "models" / "org" / "repo" / "live-model-Q4_K_M.gguf"
            lms_file.parent.mkdir(parents=True)
            lms_file.write_bytes(b"GGUF_LIVE_WEIGHTS" * 1024)

            with open(lms_file, "rb") as open_handle:
                self.assertIsNotNone(open_handle)
                locks = detect_open_file_locks([base / ".lmstudio" / "models"])
                self.assertTrue(locks)

                scan_rep, _ = run_scan(targets="lmstudio", custom_roots=[base], detect_locks=True)
                self.assertEqual(len(scan_rep.items), 1)
                self.assertIn(os.getpid(), scan_rep.items[0].active_lock_pids)
                self.assertTrue(any(f.code == "ACTIVE_PROCESS_LOCK" for f in scan_rep.findings))

                clean_rep = run_clean(
                    targets="lmstudio",
                    custom_roots=[base],
                    all_cache=True,
                    apply=True,
                    detect_locks=True,
                )
                self.assertEqual(clean_rep.freed_physical_bytes, 0)
                self.assertTrue(lms_file.exists())
                self.assertTrue(any(s.status == "skipped_locked" for s in clean_rep.skipped_actions))

    def test_uv_symlink_mode_env_and_config_detection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            uv_root = home / ".cache" / "uv" / "archive-v0" / "pkg-a"
            uv_root.mkdir(parents=True)
            (uv_root / "mod.py").write_bytes(b"print(1)" * 200)

            active, reason = detect_uv_symlink_mode(env={"UV_LINK_MODE": "symlink"}, home_dir=home)
            self.assertTrue(active)
            self.assertIn("UV_LINK_MODE", reason)

            uv_cfg = home / ".config" / "uv" / "uv.toml"
            uv_cfg.parent.mkdir(parents=True)
            uv_cfg.write_text('link-mode = "symlink"\n', encoding="utf-8")
            active2, reason2 = detect_uv_symlink_mode(env={}, home_dir=home)
            self.assertTrue(active2)
            self.assertIn("uv.toml", reason2)

            rep, _ = run_scan(targets="uv", custom_roots=[home], env={}, home_dir=home, detect_locks=False)
            self.assertTrue(any(f.code == "UV_SYMLINK_MODE_ACTIVE" for f in rep.findings))
            self.assertEqual(rep.items[0].safety, "caution")
            self.assertEqual(rep.items[0].reclaimable_bytes, 0)


if __name__ == "__main__":
    unittest.main()
