#!/usr/bin/env python3
"""Build a standalone, zero-dependency weightsweep.pyz zipapp executable."""

from __future__ import annotations

import shutil
import stat
import tempfile
import zipapp
from pathlib import Path


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    src_pkg = repo_root / "src" / "weightsweep"
    dist_dir = repo_root / "dist"
    dist_dir.mkdir(parents=True, exist_ok=True)
    target = dist_dir / "weightsweep.pyz"

    with tempfile.TemporaryDirectory(prefix="weightsweep_zipapp_") as tmp:
        stage = Path(tmp) / "stage"
        shutil.copytree(
            src_pkg,
            stage / "weightsweep",
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo"),
        )
        zipapp.create_archive(
            stage,
            target=target,
            interpreter="/usr/bin/env python3",
            main="weightsweep.cli:main",
            compressed=True,
        )

    target.chmod(target.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    print(f"Built standalone zipapp: {target} ({target.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
