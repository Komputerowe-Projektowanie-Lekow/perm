#!/usr/bin/env python
"""Download the pinned perm-1-mono weights from Hugging Face and verify SHA-256 (see configs/models.yaml).
   python scripts/download_weights.py [--dest checkpoints/perm-1-mono-perm-1.0-mono]"""
import argparse, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.utils.checkpoint import fetch_weights, load_manifest, weights_location, weights_problem, WEIGHTS_FILE  # noqa: E402


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dest", default=None, help="target directory (default: checkpoints/perm-1-mono-<version>/)"); a = ap.parse_args()
    m = load_manifest(); d = weights_location(a.dest, m)
    if a.dest or not (d / WEIGHTS_FILE).exists():   # an explicit destination is always synchronised; the default location only when empty
        fetch_weights(d, m)
    problem = weights_problem(d, m)
    if problem:
        sys.exit(f"error: {problem}")
    print(f"OK  {d}  sha256={m['weights']['sha256']}")


if __name__ == "__main__":
    main()
