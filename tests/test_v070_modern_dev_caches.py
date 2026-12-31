"""Tests for weightsweep v0.7.0: rattler/pixi, turbo, pipx, and JetBrains caches."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from weightsweep.adapters import discover_ecosystem_roots, parse_targets


class TestV070ModernDevCaches(unittest.TestCase):
    def test_aliases_resolve_to_dev(self) -> None:
        for alias in ("rattler", "pixi", "turbo", "pipx", "jetbrains"):
            self.assertEqual(parse_targets(alias), ["dev"])

    def test_discover_rattler_turbo_pipx_jetbrains(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            home = Path(td)
            expected = []
            for name in ("rattler", "turbo", "pipx", "JetBrains"):
                p = home / ".cache" / name
                p.mkdir(parents=True)
                (p / "blob.bin").write_bytes(b"0" * 1024)
                expected.append(p)
            roots = discover_ecosystem_roots("dev", home_dir=home, env={})
            for p in expected:
                self.assertIn(p, roots)


if __name__ == "__main__":
    unittest.main()
