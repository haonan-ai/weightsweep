# Contributing to `weightsweep`

Thank you for your interest in improving `weightsweep`!

## Design Principles

1. **Zero Runtime Dependencies**: Core functionality must rely strictly on the Python 3.10+ standard library so `weightsweep` runs out-of-the-box on air-gapped Linux GPU servers, macOS, and Windows without dependency conflicts.
2. **Safety First**: Never mutate user files without `--apply`. Always respect active file locks, `keep.toml` whitelists, external hardlink/symlink boundaries, and cache root containment checks.
3. **True Physical Accounting**: Report both logical size and POSIX inode-deduplicated physical reclaimable size honestly.

## Local Development Setup

```bash
git clone https://github.com/haonan-ai/weightsweep.git
cd weightsweep

# Run static lint check
ruff check src tests scripts

# Run the full test suite with warnings treated as errors (stdlib unittest or pytest)
PYTHONPATH=src python3 -W error -m unittest discover -s tests -v

# Build standalone executable zipapp
python3 scripts/build_zipapp.py
python3 dist/weightsweep.pyz demo --dir ./tmp-demo
```

## Adding a New Cache Ecosystem Adapter

1. Add root discovery rules in `discover_ecosystem_roots()` inside `src/weightsweep/adapters.py` (supporting both `--root` sandboxes and standard environment variables).
2. Implement your non-symlink-following scanner function using `measure_path()` from `src/weightsweep/fs_safety.py`.
3. Add isolated temporary-directory unit, stateful cleanup, and adversarial edge-case tests under `tests/`.
4. Verify `ruff check src tests scripts` and `python3 -W error -m unittest discover -s tests -v` pass with zero errors and zero warnings.
