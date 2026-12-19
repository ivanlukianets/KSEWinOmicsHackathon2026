#!/usr/bin/env python3
"""Tobit (left-censored) likelihood at stage 1, in place of squared error.

    python scripts/exp_censored_likelihood.py --selftest     # gradient check only
    python scripts/exp_censored_likelihood.py                # 4 configs x 4 seeds
    python scripts/exp_censored_likelihood.py --seeds 20260101,1

WHY
---
Myotube activity is left-censored at the assay floor: 15 % of values sit within
0.3 log2 of the minimum (-7.33), 4 % for T cells, 0 % for hepatocytes. Those are
not measurements of "how inactive" -- they are "below detection".

Squared error treats them as exact numbers and spends capacity learning
distinctions that do not exist. That capacity is taken from the measurable range,
which is where blocks 2 and 3 are scored. A Tobit likelihood says only
"the true value is <= c" and stops.

For an observation censored at c, with prediction mu and scale sigma:

    z    = (c - mu) / sigma
    L    = -log Phi(z)                     (censored)
    dL   = lambda(z) / sigma               lambda = phi/Phi, the inverse Mills ratio
    d2L  = lambda(z) * (lambda(z) + z) / sigma^2

and ordinary squared error otherwise. The censored gradient is always positive,
so a censored point only ever pulls the prediction down -- weakly when the
prediction is already below the floor, strongly when it is above. That is exactly
what "below detection" licenses.

This is a stage-1 intervention only. Stage 2 is fitted on actives (y > 0), which
are nowhere near the floor, so the likelihood there is unchanged. Hepatocytes
have no censored rows, so the objective reduces to squared error for that head
automatically -- no special-casing.

Targets are standardised inside each fit, so `sigma` is in units of the target's
own spread.

NOTE ON sigma, found the hard way: it is very nearly NOT a tunable. Newton
boosting sets a leaf to -sum(g)/sum(h), and for the uncensored part g and h both
carry 1/sigma^2, so it cancels exactly. Only the censored/uncensored gradient
ratio retains any dependence, and in practice sigma from 0.05 to 3.0 moves
predictions by under 0.01. The knob that matters is `floor_pad` -- how much of
the pile-up above the minimum counts as censored (5.3 % of myotube rows at 0.1,
14.8 % at 0.3, 17.4 % at 0.5).

NOTE ON WHAT TOBIT CAN AND CANNOT DO: it will not recover how far below the
floor a censored value truly sits, because the likelihood is flat down there --
every value below c is equally consistent with "below detection". That is
correct behaviour, not a weakness. What it buys is not dragging the fit toward c
on those rows, which should leave the model freer on the measurable range.

Scoring and splitting are the repository's own. This script computes no metric.
"""

from __future__ import annotations

import argparse
import contextlib
import functools
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ires.data import load_train  # noqa: E402
from ires.models import structure_specialists as ss  # noqa: E402
from ires.validation import cross_validate  # noqa: E402

EPS = 1e-9


def _mills(z: np.ndarray) -> np.ndarray:
    """phi(z)/Phi(z), computed in log space so very negative z is stable."""
    return np.exp(np.clip(norm.logpdf(z) - norm.logcdf(z), -50, 50))


def tobit_grad_hess(y_true, y_pred, c_std, sigma):
    """Gradient and hessian of the left-censored negative log-likelihood."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    censored = y_true <= c_std + 1e-8
    z = (c_std - y_pred) / sigma
    lam = _mills(z)

    grad = np.where(censored, lam / sigma, (y_pred - y_true) / sigma**2)
    hess = np.where(censored, np.maximum(lam * (lam + z), 1e-6) / sigma**2,
                    np.full_like(y_pred, 1.0 / sigma**2))
    return grad, hess


class TobitLGBM:
    """LGBMRegressor with a Tobit objective. sklearn-shaped, drop-in for a regressor."""

    def __init__(self, sigma: float = 1.0, floor_pad: float = 0.3, **kw):
        self.sigma, self.floor_pad, self.kw = sigma, floor_pad, kw

    def fit(self, X, y):
        from lightgbm import LGBMRegressor

        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=float)
        self.mu0, self.sd0 = float(y.mean()), float(y.std()) or 1.0
        ys = (y - self.mu0) / self.sd0
        c = float(y.min()) + self.floor_pad
        self.c_std = (c - self.mu0) / self.sd0
        self.n_censored = int((y <= c + 1e-8).sum())

        c_std, sigma = self.c_std, self.sigma

        # LightGBM inspects the callable's arity, so this must take exactly two
        # parameters -- functools.partial keeps the bound ones in the signature.
        def obj(y_true, y_pred):
            return tobit_grad_hess(y_true, y_pred, c_std, sigma)
        self.model = LGBMRegressor(
            objective=obj,
            n_estimators=400, learning_rate=0.05, num_leaves=15,
            min_child_samples=20, subsample=0.8, colsample_bytree=0.8,
            reg_lambda=1.0, random_state=ss.SEED, verbose=-1, **self.kw,
        ).fit(X, ys)
        return self

    def predict(self, X):
        return self.model.predict(np.asarray(X, dtype=np.float32)) * self.sd0 + self.mu0


def selftest() -> int:
    """Recover a known mean from censored data. Guards against a sign error,
    which would otherwise show up only as a quietly worse score."""
    rng = np.random.default_rng(0)
    n = 4000
    x = rng.normal(size=(n, 4)).astype(np.float32)
    truth = 2.0 * x[:, 0] - 1.0 * x[:, 1]
    y_true = truth + rng.normal(scale=0.5, size=n)
    floor = np.quantile(y_true, 0.30)
    y_obs = np.maximum(y_true, floor)              # left-censor the bottom 30 %

    from lightgbm import LGBMRegressor
    plain = LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=15,
                          random_state=0, verbose=-1).fit(x, y_obs)
    tob = TobitLGBM(sigma=1.0, floor_pad=1e-9).fit(x, y_obs)

    seen = y_obs > floor                            # the measurable range
    for name, pred in (("squared error", plain.predict(x)), ("tobit", tob.predict(x))):
        rmse_seen = float(np.sqrt(np.mean((pred[seen] - truth[seen]) ** 2)))
        corr = float(np.corrcoef(pred, truth)[0, 1])
        print(f"  {name:14s} RMSE on uncensored rows {rmse_seen:.4f}   "
              f"corr with latent truth {corr:.4f}")
    print("\n  Tobit should be at least as good on BOTH. It will not recover the latent")
    print("  mean below the floor -- the likelihood is flat there, which is the point.")
    print("  If tobit is clearly worse on either, the gradient sign is wrong.")
    return 0


@contextlib.contextmanager
def patched(sigma: float, floor_pad: float):
    """Swap stage-1 factories only; stage 2 is fitted on actives and unaffected."""
    names = [n for n in ("_lgbm_s1", "_hgb_s1") if hasattr(ss, n)]
    saved = {n: getattr(ss, n) for n in names}
    try:
        for n in names:
            setattr(ss, n, lambda *a, _s=sigma, _p=floor_pad, **k: TobitLGBM(sigma=_s, floor_pad=_p))
        yield
    finally:
        for n, fn in saved.items():
            setattr(ss, n, fn)


# sigma is held fixed: it cancels under Newton boosting (see the module docstring).
# floor_pad is the real knob -- which rows count as "below detection".
CONFIGS = {
    "base":      None,
    "tobit_p0.1": dict(sigma=1.0, floor_pad=0.1),
    "tobit_p0.3": dict(sigma=1.0, floor_pad=0.3),
    "tobit_p0.5": dict(sigma=1.0, floor_pad=0.5),
}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--seeds", default="20260101,1,7,42")
    ap.add_argument("--configs", default=",".join(CONFIGS))
    ap.add_argument("--out", default="work/censored.jsonl")
    args = ap.parse_args(argv)

    print("gradient self-test on synthetic censored data:")
    selftest()
    if args.selftest:
        return 0
    print()

    import inspect
    best = dict(use_xgb=True, cross_cell_w=0.25)
    if "detector_gamma" in inspect.signature(ss.predict_fn).parameters:
        best["detector_gamma"] = 0.25
    data = load_train()
    seeds = [int(s) for s in args.seeds.split(",")]
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    sink = out.open("a", buffering=1)

    print(f"base config: {best}")
    print(f"{'config':>12s} {'seed':>10s} {'total':>8s} {'B1+B2+B3':>9s} {'block4':>8s} {'s':>5s}")
    results: dict[str, dict[int, float]] = {}
    for name in [c.strip() for c in args.configs.split(",")]:
        kw = CONFIGS[name]
        for seed in seeds:
            t0 = time.time()
            try:
                ctx = patched(**kw) if kw else contextlib.nullcontext()
                with ctx:
                    s, _ = cross_validate(data, functools.partial(ss.predict_fn, **best),
                                          seed=seed, verbose=False)
                row = s.as_row()
                print(f"{name:>12s} {seed:>10d} {s.total:8.3f} "
                      f"{row['total']-row['discrimination']:9.3f} "
                      f"{row['discrimination']:8.3f} {round(time.time()-t0):5d}", flush=True)
                results.setdefault(name, {})[seed] = s.total
                sink.write(json.dumps(dict(config=name, seed=seed, total=s.total,
                                           discrimination=row["discrimination"])) + "\n")
            except Exception as exc:
                print(f"{name:>12s} {seed:>10d}   FAILED: {type(exc).__name__}: {exc}", flush=True)

    if "base" in results:
        print("\npaired against base:")
        for name, sc in results.items():
            if name == "base":
                continue
            shared = sorted(set(sc) & set(results["base"]))
            d = np.array([sc[s] - results["base"][s] for s in shared])
            if len(d):
                sd = d.std(ddof=1) if len(d) > 1 else float("nan")
                print(f"  {name:>12s}  mean {d.mean():+.3f}  sd {sd:.3f}  "
                      f"{int((d > 0).sum())}/{len(d)} positive")
        print("\nFold spread is ~1.0. Report paired; nested check before any headline.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
