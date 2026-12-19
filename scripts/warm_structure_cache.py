#!/usr/bin/env python3
"""Pre-build `work/structure_features.csv` so submission day pays only for folding.

    python scripts/warm_structure_cache.py                              # training
    python scripts/warm_structure_cache.py --input work/benchmark.csv   # and a benchmark

`load_structure_features` is keyed by `guid` and folds anything it has not seen,
so the training fold cost is paid once per machine and the benchmark cost is
paid every time -- benchmark guids are new by construction. The cache is ~1 MB
and lives in git-ignored `work/`, so it does NOT travel with a clone: whoever
runs the submission has to warm it on that machine, or carry the file across.

RESUMABLE. The library folds a whole batch and writes the cache once at the
end, so an interrupt at 95 % costs the lot. This script folds in chunks and
writes after each one, via a temp file and `os.replace`, which is atomic on
POSIX and Windows. An interrupt therefore costs at most one chunk, and can
never leave a half-written CSV behind. Re-running picks up where it stopped.

Values are identical to the one-shot path: the same
`structure.compute_structure_features` does the work and folding is per
sequence, so chunking changes nothing but when the file is written.

Timing, measured on 2 cores: ~1.3 s of CPU per 600 nt sequence and ~2.3 s at
770 nt, folding being O(n^3) in length. That is CPU time -- divide by your core
count for wall clock, which is where the "0.75 s/sequence" in the runbook came
from. A cold training cache is roughly 20 minutes on 2 cores.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ires.data import load_benchmark, load_train  # noqa: E402
from ires.features.structure import (  # noqa: E402
    CACHE_PATH,
    STRUCTURE_COLUMNS,
    compute_structure_features,
    load_structure_features,
)

CHUNK = 50


def _read_cache(path: Path) -> pd.DataFrame:
    """Existing cache, or an empty frame with the right columns.

    `keep="first"` matches `load_structure_features`, so a cache this script
    writes is read back the same way the library would read any other.
    """
    if not path.exists():
        return pd.DataFrame(columns=["guid", *STRUCTURE_COLUMNS])
    cached = pd.read_csv(path)
    cached["guid"] = cached["guid"].astype(str)
    return cached.drop_duplicates(subset="guid", keep="first")


def _write_cache(frame: pd.DataFrame, path: Path) -> None:
    """Atomic replace, so an interrupt mid-write cannot truncate the cache.

    The temp file is a sibling, so it is on the same filesystem and `os.replace`
    is a rename rather than a copy.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    frame.to_csv(tmp, index=False)
    os.replace(tmp, path)


def warm(
    frame: pd.DataFrame, cache_path: Path, chunk: int = CHUNK, label: str = ""
) -> int:
    """Fold whatever `frame` needs that the cache lacks. Returns rows folded."""
    cached = _read_cache(cache_path)
    known = set(cached["guid"])

    seen: set[str] = set()
    todo: list[tuple[str, str]] = []
    for guid, seq in zip(
        frame["guid"].astype(str), frame["sequence"].astype(str)
    ):
        if guid not in known and guid not in seen:
            seen.add(guid)
            todo.append((guid, seq))

    if not todo:
        print(f"  {label}: {len(frame)} sequences, all cached, nothing to fold")
        return 0

    print(f"  {label}: {len(todo)} to fold in chunks of {chunk}")
    started = time.time()
    for i in range(0, len(todo), chunk):
        part = todo[i : i + chunk]
        extra = compute_structure_features([g for g, _ in part], [s for _, s in part])
        cached = pd.concat([cached, extra], ignore_index=True)
        _write_cache(cached, cache_path)
        done = min(i + chunk, len(todo))
        rate = (time.time() - started) / done
        print(
            f"    {done}/{len(todo)}  {rate:.2f}s/seq  "
            f"eta {rate * (len(todo) - done) / 60:.1f} min",
            flush=True,
        )
    print(f"  {label}: folded {len(todo)} in {time.time() - started:.0f}s")
    return len(todo)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--input", help="also warm these benchmark sequences")
    ap.add_argument("--cache", default=str(CACHE_PATH), help="cache path")
    ap.add_argument(
        "--chunk",
        type=int,
        default=CHUNK,
        help="rows per write; 0 folds everything before writing (the old behaviour)",
    )
    ap.add_argument(
        "--skip-training", action="store_true", help="warm only --input"
    )
    args = ap.parse_args(argv)

    cache_path = Path(args.cache)
    print(f"cores: {os.cpu_count() or 1} | cache: {cache_path}")

    frames: list[tuple[str, pd.DataFrame]] = []
    if not args.skip_training:
        frames.append(("training", load_train()))
    if args.input:
        frames.append((args.input, load_benchmark(args.input)))
    if not frames:
        print("nothing to do: --skip-training with no --input")
        return 2

    for label, frame in frames:
        if args.chunk > 0:
            warm(frame, cache_path, chunk=args.chunk, label=label)
        else:
            started = time.time()
            load_structure_features(frame, cache_path=cache_path)
            print(f"  {label}: {len(frame)} in {time.time() - started:.0f}s (one shot)")

    # Proves the cache is complete and readable, and would have raised already
    # if a chunk had gone missing.
    for label, frame in frames:
        feats = load_structure_features(frame, cache_path=cache_path, compute_missing=False)
        print(f"  verified {label}: {feats.shape}")

    size = cache_path.stat().st_size / 1e6 if cache_path.exists() else 0.0
    print(f"warm. {cache_path} is {size:.1f} MB (git-ignored -- it does not travel with a clone)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
