#!/usr/bin/env python3
"""Does `posk` stack with the shipped Tobit + seed averaging?

    python scripts/verify_posk.py                 # 4 arms x 4 seeds, ~25 min
    python scripts/verify_posk.py --seeds 20260101,1

posk (+0.510, EXP-021), Tobit (+0.143, EXP-018) and seed averaging (+0.097,
EXP-016) all act on stage 1. Tobit and averaging turned out to be substantially
redundant (-0.112 interaction, EXP-019); posk may be too. Measured, not assumed.

  plain      structure model with detector + cross-cell, nothing else
  posk       plain + positional k-mers
  shipping   plain + Tobit + 3-seed averaging
  both       all of it
"""

from __future__ import annotations

import argparse
import contextlib
import functools
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from exp_battery import arm_posk  # noqa: E402
from ires.data import load_train  # noqa: E402
from ires.models import shipping  # noqa: E402
from ires.validation import cross_validate  # noqa: E402

ARMS = {
    "plain":    (False, dict(floor_pad=0.0, n_seeds=1)),
    "posk":     (True,  dict(floor_pad=0.0, n_seeds=1)),
    "shipping": (False, dict(floor_pad=0.1, n_seeds=3)),
    "both":     (True,  dict(floor_pad=0.1, n_seeds=3)),
}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", default="20260101,1,7,42")
    ap.add_argument("--arms", default=",".join(ARMS))
    args = ap.parse_args(argv)
    seeds = [int(s) for s in args.seeds.split(",")]
    data = load_train()

    print(f"{'arm':>10s} {'seed':>10s} {'total':>8s} {'B1+B2+B3':>9s} {'block4':>8s} {'s':>5s}")
    res: dict[str, dict[int, float]] = {}
    for name in [a.strip() for a in args.arms.split(",")]:
        use_posk, kw = ARMS[name]
        for seed in seeds:
            t0 = time.time()
            with (arm_posk() if use_posk else contextlib.nullcontext()):
                s, _ = cross_validate(data, functools.partial(shipping.predict_fn, **kw),
                                      seed=seed, verbose=False)
            row = s.as_row()
            print(f"{name:>10s} {seed:>10d} {s.total:8.3f} "
                  f"{row['total']-row['discrimination']:9.3f} {row['discrimination']:8.3f} "
                  f"{round(time.time()-t0):5d}", flush=True)
            res.setdefault(name, {})[seed] = s.total

    if "plain" in res:
        print("\npaired against plain:")
        for name in ("posk", "shipping", "both"):
            if name not in res:
                continue
            shared = sorted(set(res[name]) & set(res["plain"]))
            d = np.array([res[name][s] - res["plain"][s] for s in shared])
            sd = d.std(ddof=1) if len(d) > 1 else float("nan")
            print(f"  {name:>10s}  mean {d.mean():+.3f}  sd {sd:.3f}  "
                  f"{int((d > 0).sum())}/{len(d)} positive")
        if {"posk", "shipping", "both"} <= set(res):
            sh = sorted(set(res["plain"]))
            p = np.mean([res["posk"][s] - res["plain"][s] for s in sh])
            t = np.mean([res["shipping"][s] - res["plain"][s] for s in sh])
            b = np.mean([res["both"][s] - res["plain"][s] for s in sh])
            print(f"\n  additive would predict {p + t:+.3f}; both measured {b:+.3f} "
                  f"({b - (p + t):+.3f} interaction)")
            print("\nShip `both` only if it beats every single arm on the paired mean."
                  "\nIf posk alone is within noise of both, ship posk alone -- fewer moving parts.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
