#!/usr/bin/env python3
"""A battery of untried ideas, each paired across seeds against the same base.

    python scripts/exp_battery.py                      # all configs, 4 seeds
    python scripts/exp_battery.py --configs base,posk  # pick
    python scripts/exp_battery.py --seeds 20260101,1   # quicker

Each arm is a self-contained hypothesis with a reason to exist. All of them hook
in by patching module globals inside a context manager and restoring after, so
no owned file is edited.

ARMS
----
posk   Positional k-mers. The myotube actives sit in a tight 618-820 nt band and
       k-mer counts discard position entirely. EXP-011's CNN tried to LEARN
       positional structure from 1,365 sequences and failed; this encodes it
       explicitly instead, which is a different bet. Sequence split into bins,
       4-mers counted per bin, plus band-relative length terms.

whiten Whitened kNN space. Measured: 5-mer cosine similarity correlates +0.46
       with pairwise GC similarity, so the "nearest neighbour" is substantially
       the most GC-similar sequence rather than the most homologous. Whitening
       to 64 components drops that to +0.09. This is what the Cell Painting
       field calls sphering, and for the same reason. PCA is fitted on the
       TRAINING fold only.

winsor Winsorised stage-2 targets. Stage 2 is fitted on actives with squared
       error, and hepatocyte actives reach 3.65 log2 against a spread of 0.43 --
       a handful of extremes can dominate the loss. Clips targets at mu +- k sd
       inside each fit. Blocks 2 and 4 are rank-based, so this can only help or
       be neutral there.

BASE is the shipped configuration. Scoring and splitting are the repository's own.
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ires.data import load_train  # noqa: E402
from ires.features import kmers as K  # noqa: E402
from ires.models import structure_specialists as ss  # noqa: E402
from ires.validation import cross_validate  # noqa: E402

BASE = dict(use_xgb=True, cross_cell_w=0.25, detector_gamma=0.25)
BANDS = (618.0, 820.0)        # the myotube active band, from the warm-up


# ---------------------------------------------------------------- positional
def _positional(seqs, n_bins: int = 5, k: int = 3):
    """k-mer counts per positional bin, plus where the length sits in the band."""
    from itertools import product

    idx = {"".join(p): i for i, p in enumerate(product("ACGT", repeat=k))}
    out = np.zeros((len(seqs), n_bins * len(idx) + 3), np.float32)
    lo, hi = BANDS
    for r, s in enumerate(seqs):
        n = len(s)
        for b in range(n_bins):
            seg = s[n * b // n_bins : n * (b + 1) // n_bins]
            base = b * len(idx)
            for i in range(len(seg) - k + 1):
                j = idx.get(seg[i : i + k])
                if j is not None:
                    out[r, base + j] += 1.0
            out[r, base : base + len(idx)] /= max(len(seg) - k + 1, 1)
        out[r, -3] = 1.0 if lo <= n <= hi else 0.0
        out[r, -2] = (n - (lo + hi) / 2) / ((hi - lo) / 2)
        out[r, -1] = abs(out[r, -2])
    return out


@contextlib.contextmanager
def arm_posk():
    original = K.build_features

    def wrapped(seqs, kmax=4):
        return np.hstack([original(seqs, kmax=kmax), _positional(seqs)]).astype(np.float32)

    K.build_features = ss.build_features = wrapped
    try:
        yield
    finally:
        K.build_features = ss.build_features = original


# ------------------------------------------------------------------- whiten
@contextlib.contextmanager
def arm_whiten(n_components: int = 64):
    """PCA-whiten the 5-mer space the kNN runs in. Fitted on the first call of
    each fold, which is the training matrix; the second is the test one."""
    from sklearn.decomposition import PCA

    original = K.kmer_matrix
    state: dict = {}

    def wrapped(seqs, k):
        raw = original(seqs, k)
        if k != 5:
            return raw
        if state.get("n") != len(seqs) or "pca" not in state:
            if "pca" not in state or state.get("fit_len") is None:
                state["pca"] = PCA(n_components=min(n_components, raw.shape[0]),
                                   whiten=True, random_state=0).fit(raw)
                state["fit_len"] = len(seqs)
                return state["pca"].transform(raw).astype(np.float32)
        return state["pca"].transform(raw).astype(np.float32)

    def reset_each_fold(seqs, k):
        # a new training matrix is always the larger one; refit on it
        raw = original(seqs, k)
        if k != 5:
            return raw
        if state.get("fit_len") is None or len(seqs) > state.get("fit_len", 0):
            state["pca"] = PCA(n_components=min(n_components, raw.shape[0] - 1),
                               whiten=True, random_state=0).fit(raw)
            state["fit_len"] = len(seqs)
        return state["pca"].transform(raw).astype(np.float32)

    K.kmer_matrix = ss.kmer_matrix = reset_each_fold
    try:
        yield
    finally:
        K.kmer_matrix = ss.kmer_matrix = original


# ------------------------------------------------------------------- winsor
@contextlib.contextmanager
def arm_winsor(k_sd: float = 2.5):
    """Clip stage-2 targets at mu +- k_sd inside each fit."""
    names = ["_lgbm_s2", "_xgb_s2", "_hgb_s2", "_et_s2"]
    saved = {n: getattr(ss, n) for n in names if hasattr(ss, n)}

    def wrap(factory):
        def make(*a, **kw):
            est = factory(*a, **kw)
            inner = est.fit

            def fit(X, y):
                y = np.asarray(y, float)
                mu, sd = y.mean(), y.std() or 1.0
                return inner(X, np.clip(y, mu - k_sd * sd, mu + k_sd * sd))

            est.fit = fit
            return est

        return make

    try:
        for n, f in saved.items():
            setattr(ss, n, wrap(f))
        yield
    finally:
        for n, f in saved.items():
            setattr(ss, n, f)


ARMS = {"base": None, "posk": arm_posk, "whiten": arm_whiten, "winsor": arm_winsor}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", default="20260101,1,7,42")
    ap.add_argument("--configs", default=",".join(ARMS))
    ap.add_argument("--out", default="work/battery.jsonl")
    args = ap.parse_args(argv)

    data = load_train()
    seeds = [int(s) for s in args.seeds.split(",")]
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    sink = out.open("a", buffering=1)

    print(f"{'arm':>8s} {'seed':>10s} {'total':>8s} {'B1+B2+B3':>9s} {'block4':>8s} {'s':>5s}")
    res: dict[str, dict[int, float]] = {}
    for name in [c.strip() for c in args.configs.split(",")]:
        maker = ARMS[name]
        for seed in seeds:
            t0 = time.time()
            try:
                with (maker() if maker else contextlib.nullcontext()):
                    s, _ = cross_validate(data, functools.partial(ss.predict_fn, **BASE),
                                          seed=seed, verbose=False)
                row = s.as_row()
                print(f"{name:>8s} {seed:>10d} {s.total:8.3f} "
                      f"{row['total']-row['discrimination']:9.3f} {row['discrimination']:8.3f} "
                      f"{round(time.time()-t0):5d}", flush=True)
                res.setdefault(name, {})[seed] = s.total
                sink.write(json.dumps(dict(arm=name, seed=seed, total=s.total)) + "\n")
            except Exception as exc:
                print(f"{name:>8s} {seed:>10d}   FAILED: {type(exc).__name__}: {exc}", flush=True)

    if "base" in res:
        print("\npaired against base:")
        for name, sc in res.items():
            if name == "base":
                continue
            shared = sorted(set(sc) & set(res["base"]))
            d = np.array([sc[s] - res["base"][s] for s in shared])
            if len(d):
                sd = d.std(ddof=1) if len(d) > 1 else float("nan")
                print(f"  {name:>8s}  mean {d.mean():+.3f}  sd {sd:.3f}  "
                      f"{int((d > 0).sum())}/{len(d)} positive")
        print("\nFold spread ~1.0. Anything under ~0.3 paired is not worth shipping tonight.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
