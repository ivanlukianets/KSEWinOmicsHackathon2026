#!/usr/bin/env python3
"""Pre-build `work/structure_features.csv` so submission day pays only for the benchmark.

    python scripts/warm_structure_cache.py           # training sequences
    python scripts/warm_structure_cache.py --input work/benchmark.csv   # and a benchmark

`load_structure_features` is keyed by `guid` and folds anything it has not seen,
so the training fold cost is paid once per machine and the benchmark cost is
paid every time -- benchmark guids are new by construction. The cache is ~1 MB
and lives in git-ignored `work/`, so it does NOT travel with a clone: whoever
runs the submission has to warm it on that machine.

Measured on 2 cores: 0.75 s/sequence, so a cold training cache is ~21 minutes.
ViennaRNA folding is O(n^3) in sequence length and parallelises across cores,
so divide by your core count.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ires.data import load_benchmark, load_train  # noqa: E402
from ires.features.structure import CACHE_PATH, load_structure_features  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", help="also warm these benchmark sequences")
    args = ap.parse_args(argv)

    cores = os.cpu_count() or 1
    print(f"cores: {cores} | cache: {CACHE_PATH}")

    frames = [("training", load_train())]
    if args.input:
        frames.append((args.input, load_benchmark(args.input)))

    for label, frame in frames:
        started = time.time()
        features = load_structure_features(frame)
        elapsed = time.time() - started
        print(f"  {label}: {len(frame)} sequences -> {features.shape} in {elapsed:.0f}s")

    size = CACHE_PATH.stat().st_size / 1e6 if CACHE_PATH.exists() else 0.0
    print(f"warm. {CACHE_PATH} is {size:.1f} MB "
          f"(git-ignored -- it does not travel with a clone)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
