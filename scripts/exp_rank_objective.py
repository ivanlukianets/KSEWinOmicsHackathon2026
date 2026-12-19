#!/usr/bin/env python3
"""Learning-to-rank objectives in place of squared error.

    python scripts/exp_rank_objective.py                      # all configs, 4 seeds
    python scripts/exp_rank_objective.py --seeds 20260101,1   # quicker
    python scripts/exp_rank_objective.py --configs base,s2_lgb
    python scripts/exp_rank_objective.py --gpu                # XGBoost on CUDA

WHY
---
54 of the 75 points are rank statistics: block 1 is AUPRC, blocks 2 and 4 are
Spearman. Every model in this repository is fitted with pointwise squared error,
which estimates a conditional mean and produces an ordering as a by-product.
LightGBM and XGBoost both have objectives that optimise the ordering directly.

This is NOT Stiven's EXP-007 rank-target test. That transformed `y` and kept the
squared loss. This changes the loss and leaves `y` alone.

The group structure matches the scoring population exactly, which is the part
worth getting right:
  * stage 1 is fitted on all measured rows -> one query over all of them, which
    is the population block 1's AUPRC is computed over;
  * stage 2 is fitted on actives only -> one query over the actives, which is
    the population block 2's Spearman is computed over.

HOW IT HOOKS IN
---------------
`structure_specialists` builds its learners through module-level factories
(`_lgbm_s1`, `_hgb_s1`, `_lgbm_s2`, `_xgb_s2`, ...) that are looked up as globals
at call time. This script swaps those factories for ranker-producing ones and
restores them afterwards, so Marko's file is never edited. Stage-2 outputs are
z-scored downstream, so the rankers' arbitrary output scale is harmless.

Scoring and splitting are the repository's own -- `ires.scoring`,
`ires.validation.cross_validate`. This script computes no metric of its own.

NOTE ON THE GPU: the data is 1,686 rows. This is CPU-bound and a GPU will not
help; `--gpu` is there only so you can confirm that for yourself.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ires.data import load_train  # noqa: E402
from ires.models import structure_specialists as ss  # noqa: E402
from ires.validation import cross_validate  # noqa: E402

N_BINS = 32
"""Ordinal grades for the ranking objective. Rankers need integer relevance;
binning the continuous target into quantiles keeps the ordering and bounds the
label range. 32 is fine-grained next to 207-895 actives and avoids the
2^r - 1 gain blow-up that a raw label range would cause."""


def _grades(y: np.ndarray, n_bins: int = N_BINS) -> np.ndarray:
    """Quantile-bin a continuous target into 0..n_bins-1, ties kept together."""
    ranks = pd.Series(y).rank(method="average").to_numpy()
    grades = np.floor((ranks - 1) / len(y) * n_bins).astype(int)
    return np.clip(grades, 0, n_bins - 1)


class _SingleQueryRanker:
    """sklearn-shaped wrapper so a ranker can stand in for a regressor.

    One query group covering every row it is fitted on. That is deliberate: the
    fit population is already the scored population (all rows for stage 1,
    actives for stage 2), so one group is exactly the list being ranked.
    """

    def __init__(self, kind: str, gpu: bool = False, **kw):
        self.kind, self.gpu, self.kw = kind, gpu, kw

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=float)
        grades = _grades(y)
        if self.kind == "lgb":
            from lightgbm import LGBMRanker

            self.model = LGBMRanker(
                objective="lambdarank",
                n_estimators=400, learning_rate=0.05, num_leaves=15,
                min_child_samples=20, subsample=0.8, colsample_bytree=0.8,
                reg_lambda=1.0, random_state=ss.SEED, verbose=-1,
                label_gain=list(range(N_BINS)),       # linear gains; 2^r-1 overflows
                lambdarank_truncation_level=max(len(y), 100),
                **self.kw,
            ).fit(X, grades, group=[len(y)])
        else:
            from xgboost import XGBRanker

            self.model = XGBRanker(
                objective="rank:pairwise",
                n_estimators=300, learning_rate=0.04, max_depth=3,
                min_child_weight=8, subsample=0.8, colsample_bytree=0.7,
                reg_lambda=3.0, random_state=ss.SEED, verbosity=0,
                device="cuda" if self.gpu else "cpu", tree_method="hist",
                **self.kw,
            ).fit(X, grades, group=[len(y)])
        return self

    def predict(self, X):
        return self.model.predict(np.asarray(X, dtype=np.float32))


def _factory(kind: str, gpu: bool):
    return lambda *a, **k: _SingleQueryRanker(kind, gpu=gpu)


@contextlib.contextmanager
def patched(stage1: str | None, stage2: str | None, gpu: bool):
    """Swap the module's learner factories, then put them back."""
    names1 = ["_lgbm_s1", "_hgb_s1"]
    names2 = ["_lgbm_s2", "_xgb_s2", "_hgb_s2", "_et_s2"]
    saved = {n: getattr(ss, n) for n in names1 + names2 if hasattr(ss, n)}
    try:
        if stage1:
            for n in names1:
                if hasattr(ss, n):
                    setattr(ss, n, _factory(stage1, gpu))
        if stage2:
            for n in names2:
                if hasattr(ss, n):
                    setattr(ss, n, _factory(stage2, gpu))
        yield
    finally:
        for n, fn in saved.items():
            setattr(ss, n, fn)


CONFIGS = {
    "base":        dict(stage1=None,  stage2=None),
    "s2_lgb":      dict(stage1=None,  stage2="lgb"),
    "s2_xgb":      dict(stage1=None,  stage2="xgb"),
    "s1_lgb":      dict(stage1="lgb", stage2=None),
    "s1s2_lgb":    dict(stage1="lgb", stage2="lgb"),
}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", default="20260101,1,7,42")
    ap.add_argument("--configs", default=",".join(CONFIGS))
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--out", default="work/rank_objective.jsonl")
    args = ap.parse_args(argv)

    seeds = [int(s) for s in args.seeds.split(",")]
    names = [c.strip() for c in args.configs.split(",")]
    data = load_train()

    # The current best configuration; detector_gamma only exists once PR #6 lands.
    import inspect
    best = dict(use_xgb=True, cross_cell_w=0.25)
    if "detector_gamma" in inspect.signature(ss.predict_fn).parameters:
        best["detector_gamma"] = 0.25
    else:
        print("note: detector_gamma not in this checkout -- running without it "
              "(merge PR #6 for the +0.26)\n", file=sys.stderr)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    sink = out.open("a", buffering=1)

    print(f"base config: {best}")
    print(f"{'config':>12s} {'seed':>10s} {'total':>8s} {'B1+B2+B3':>9s} {'block4':>8s} {'s':>5s}")
    results: dict[str, dict[int, float]] = {}
    import functools

    for name in names:
        cfg = CONFIGS[name]
        for seed in seeds:
            t0 = time.time()
            try:
                with patched(cfg["stage1"], cfg["stage2"], args.gpu):
                    s, _ = cross_validate(
                        data, functools.partial(ss.predict_fn, **best),
                        seed=seed, verbose=False)
                row = s.as_row()
                rest = row["total"] - row["discrimination"]
                print(f"{name:>12s} {seed:>10d} {s.total:8.3f} {rest:9.3f} "
                      f"{row['discrimination']:8.3f} {round(time.time()-t0):5d}", flush=True)
                results.setdefault(name, {})[seed] = s.total
                sink.write(json.dumps(dict(config=name, seed=seed, total=s.total,
                                           discrimination=row["discrimination"])) + "\n")
            except Exception as exc:                      # keep the series alive
                print(f"{name:>12s} {seed:>10d}   FAILED: {type(exc).__name__}: {exc}",
                      flush=True)

    if "base" in results:
        print("\npaired against base:")
        for name, scores in results.items():
            if name == "base":
                continue
            shared = sorted(set(scores) & set(results["base"]))
            d = np.array([scores[s] - results["base"][s] for s in shared])
            if len(d):
                sd = d.std(ddof=1) if len(d) > 1 else float("nan")
                print(f"  {name:>12s}  mean {d.mean():+.3f}  sd {sd:.3f}  "
                      f"{int((d > 0).sum())}/{len(d)} positive")
        print("\nA gain smaller than the fold spread (~1.0) is not a gain. "
              "Report paired, and run a nested check before quoting a headline.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
