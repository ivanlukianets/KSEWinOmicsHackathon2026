#!/usr/bin/env python3
"""Verify the shipping configuration before it goes near the submission path.

    python scripts/verify_shipping.py                 # 4 seeds, paired, ~15 min on your box
    python scripts/verify_shipping.py --seeds 20260101,1

Tobit (+0.143, EXP-018) and seed averaging (+0.097, EXP-016) were each measured
against the same base, but NEVER TOGETHER. They could be additive, redundant, or
interfering. This answers that before anything ships.

Four arms, paired on identical folds:
  base      current submission model
  tobit     base + Tobit stage 1
  avg       base + 3-seed averaging
  shipping  both

Scoring and splitting are the repository's own.
"""

from __future__ import annotations

import argparse
import functools
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ires.data import load_train  # noqa: E402
from ires.models import shipping  # noqa: E402
from ires.validation import cross_validate  # noqa: E402

ARMS = {
    "base":     dict(floor_pad=0.0, n_seeds=1),
    "tobit":    dict(floor_pad=0.1, n_seeds=1),
    "avg":      dict(floor_pad=0.0, n_seeds=3),
    "shipping": dict(floor_pad=0.1, n_seeds=3),
}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", default="20260101,1,7,42")
    args = ap.parse_args(argv)
    seeds = [int(s) for s in args.seeds.split(",")]
    data = load_train()

    print(f"{'arm':>10s} {'seed':>10s} {'total':>8s} {'B1+B2+B3':>9s} {'block4':>8s} {'s':>5s}")
    res: dict[str, dict[int, float]] = {}
    for arm, kw in ARMS.items():
        for seed in seeds:
            t0 = time.time()
            s, _ = cross_validate(data, functools.partial(shipping.predict_fn, **kw),
                                  seed=seed, verbose=False)
            row = s.as_row()
            print(f"{arm:>10s} {seed:>10d} {s.total:8.3f} "
                  f"{row['total']-row['discrimination']:9.3f} {row['discrimination']:8.3f} "
                  f"{round(time.time()-t0):5d}", flush=True)
            res.setdefault(arm, {})[seed] = s.total

    print("\npaired against base:")
    for arm in ("tobit", "avg", "shipping"):
        d = np.array([res[arm][s] - res["base"][s] for s in seeds])
        print(f"  {arm:>10s}  mean {d.mean():+.3f}  sd {d.std(ddof=1):.3f}  "
              f"{int((d > 0).sum())}/{len(d)} positive")
    t = np.mean([res["tobit"][s] - res["base"][s] for s in seeds])
    a = np.mean([res["avg"][s] - res["base"][s] for s in seeds])
    sh = np.mean([res["shipping"][s] - res["base"][s] for s in seeds])
    print(f"\n  additive would predict {t + a:+.3f}; shipping measured {sh:+.3f} "
          f"({sh - (t + a):+.3f} interaction)")
    print("\nShip only if `shipping` is positive on every seed AND beats both single"
          "\narms. If it does not, ship the better single arm instead.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
