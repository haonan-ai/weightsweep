"""Adversarial & boundary edge-case tests: HTML `</script>` XSS escaping & strict CSP,
CJK/Unicode/special-character filenames, permission-denied directories, symlink escape
prevention outside cache roots, empty inputs, and CLI exit code contracts.
"""

from __future__ import annotations

import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from weightsweep.cli import main
from weightsweep.demo import create_demo_sandbox
from weightsweep.engine import _assert_within_allowed_roots, run_scan
from weightsweep.html_report import json_for_inline_script, render_html_report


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


class AdversarialAndCliTests(unittest.TestCase):
    def test_html_report_escapes_script_breakout_and_enforces_strict_csp(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            if os.name != "nt":
                evil_file = (
                    base
                    / ".lmstudio"
                    / "models"
                    / "evil<script>org"
                    / "pwn</script><script>alert('xss')</script>&name.gguf.part"
                )
                evil_file.parent.mkdir(parents=True, exist_ok=True)
                evil_file.write_bytes(b"PAYLOAD" * 200)
                rep, _ = run_scan(targets="lmstudio", custom_roots=[base], detect_locks=False)
            else:
                sandbox = create_demo_sandbox(base / "demo")
                rep, _ = run_scan(custom_roots=[sandbox], detect_locks=False)
                rep.items[0].label = "pwn</script><script>alert('xss')</script>&name.gguf"
                rep.items[0].notes = "<img src=x onerror=alert(1)>"

            html_doc = render_html_report(rep)

            self.assertIn("default-src 'none'", html_doc)
            self.assertNotIn("</script><script>", html_doc)
            self.assertNotIn("<script>alert", html_doc)
            self.assertIn("\\u003c/script\\u003e", html_doc)

            # Confirm inline JSON helper round-trips back to identical Python object when parsed by JSON
            encoded = json_for_inline_script({"k": "</script>&<!--\u2028\u2029"})
            self.assertNotIn("</script>", encoded)
            self.assertEqual(json.loads(encoded)["k"], "</script>&<!--\u2028\u2029")

    def test_unicode_cjk_spaces_brackets_and_quotes_in_filenames(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            root = base / "缓存 根目录 (v1)"
            qdir = base / "隔离区 [备份]"
            env = {"WEIGHTSWEEP_CONFIG_DIR": str(base / "配置")}

            weird_dir = root / ".lmstudio" / "models" / "通义千问 Qwen" / "模型 [测试] #1"
            weird_dir.mkdir(parents=True)
            weird_part = weird_dir / "权重 (Q4_K_M) 'draft'.gguf.part"
            weird_part.write_bytes(b"CJK_UNICODE_TEST" * 512)

            code, out, _ = _run_cli(["audit", "--root", str(root), "--json"], env=env)
            self.assertEqual(code, 0)
            rep = json.loads(out)
            self.assertEqual(len(rep["items"]), 1)

            cc, _, _ = _run_cli(
                ["clean", "--root", str(root), "--safe-only", "--quarantine", str(qdir), "--apply"],
                env=env,
            )
            self.assertEqual(cc, 0)
            self.assertFalse(weird_part.exists())

            rc, _, _ = _run_cli(["restore", "latest", "--quarantine", str(qdir)], env=env)
            self.assertEqual(rc, 0)
            self.assertTrue(weird_part.exists())

    def test_symlink_pointing_outside_cache_never_deletes_external_target(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            outside_secret = base / "outside_precious_data.txt"
            outside_secret.write_bytes(b"DO_NOT_DELETE_ME")

            cache_root = base / "cache_root"
            lms_dir = cache_root / ".lmstudio" / "models" / "org"
            lms_dir.mkdir(parents=True)
            escape_link = lms_dir / "escape.gguf.part"
            os.symlink(outside_secret, escape_link)

            env = {"WEIGHTSWEEP_CONFIG_DIR": str(base / "cfg")}
            _run_cli(["clean", "--root", str(cache_root), "--all-cache", "--apply"], env=env)
            # External file MUST remain 100% intact!
            self.assertTrue(outside_secret.exists())
            self.assertEqual(outside_secret.read_bytes(), b"DO_NOT_DELETE_ME")

            # Direct boundary guard check against path traversal & root self-deletion
            allowed = [(cache_root / ".lmstudio" / "models").resolve()]
            with self.assertRaises(PermissionError):
                _assert_within_allowed_roots(outside_secret, allowed)
            with self.assertRaises(PermissionError):
                _assert_within_allowed_roots(allowed[0], allowed)

    def test_permission_denied_subdirectory_handled_gracefully(self) -> None:
        if hasattr(os, "geteuid") and os.geteuid() == 0:
            self.skipTest("chmod 000 does not block root user")
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            pip_dir = base / ".cache" / "pip" / "wheels"
            locked_sub = pip_dir / "unreadable_subdir"
            locked_sub.mkdir(parents=True)
            (pip_dir / "ok.whl").write_bytes(b"WHEEL" * 100)
            (locked_sub / "secret.whl").write_bytes(b"HIDDEN" * 100)

            os.chmod(locked_sub, 0o000)
            try:
                rep, _ = run_scan(targets="pip", custom_roots=[base], detect_locks=False)
                self.assertGreaterEqual(rep.total_physical_bytes, 500)
            finally:
                os.chmod(locked_sub, 0o755)

    def test_empty_and_nonexistent_roots_return_clean_zero_report(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            empty = Path(tmp) / "empty_mount"
            empty.mkdir()
            code, out, _ = _run_cli(["scan", "--root", str(empty), "--json"])
            self.assertEqual(code, 0)
            data = json.loads(out)
            self.assertEqual(data["total_physical_bytes"], 0)
            self.assertEqual(data["items"], [])

    def test_cli_budget_and_findings_exit_codes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sandbox = create_demo_sandbox(Path(tmp) / "demo")
            c_over, _, _ = _run_cli(["audit", "--root", str(sandbox), "--warn-over", "100K", "--no-color"])
            self.assertEqual(c_over, 2)

            c_under, _, _ = _run_cli(["audit", "--root", str(sandbox), "--warn-over", "100G", "--no-color"])
            self.assertEqual(c_under, 0)

            c_find, _, _ = _run_cli(["audit", "--root", str(sandbox), "--fail-on-findings", "--no-color"])
            self.assertEqual(c_find, 2)

    def test_cli_error_flags_and_help(self) -> None:
        c_help, out_help, _ = _run_cli([])
        self.assertEqual(c_help, 0)
        self.assertIn("weightsweep", out_help)

        c_conflict, _, err_c = _run_cli(["clean", "--dry-run", "--apply"])
        self.assertEqual(c_conflict, 1)
        self.assertIn("cannot be used together", err_c)

        c_keep_missing, _, _ = _run_cli(["keep", "add"])
        self.assertEqual(c_keep_missing, 1)


if __name__ == "__main__":
    unittest.main()
