"""Module entrypoint for `python -m weightsweep`."""

from __future__ import annotations

import sys

from weightsweep.cli import main

if __name__ == "__main__":
    sys.exit(main())
