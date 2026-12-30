"""Tests for weightsweep v0.6.0: W&B, Electron, Cypress, and node-gyp cache discovery."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from weightsweep.adapters import discover_ecosystem_roots as discover_roots
from weightsweep.adapters import parse_targets


class TestV060WandbElectronCypress(unittest.TestCase):
    def test_aliases_and_default_plus_env_discovery(self) -> None:
        self.assertEqual(parse_targets("wandb,electron,cypress,node-gyp,mypy"), ["dev"])
        with tempfile.TemporaryDirectory() as td:
            home = Path(td)
            for rel in (
                ".cache/wandb",
                ".local/share/wandb/artifacts",
                ".cache/electron",
                ".cache/electron-builder",
                ".cache/Cypress",
                ".cache/node-gyp",
            ):
                d = home / rel
                d.mkdir(parents=True)
                (d / "blob.bin").write_bytes(b"0" * 1024)

            roots = discover_roots("dev", home_dir=home, env={})
            names = {r.name for r in roots}
            self.assertIn("wandb", names)
            self.assertIn("artifacts", names)
            self.assertIn("electron", names)
            self.assertIn("electron-builder", names)
            self.assertIn("Cypress", names)
            self.assertIn("node-gyp", names)

            custom_wb = home / "custom-wb-cache"
            custom_wb.mkdir()
            roots_env = discover_roots("dev", home_dir=home, env={"WANDB_CACHE_DIR": str(custom_wb)})
            self.assertIn(custom_wb, roots_env)


if __name__ == "__main__":
    unittest.main()
