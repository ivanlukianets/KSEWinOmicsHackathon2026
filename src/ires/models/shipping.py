"""The shipping configuration: structure model + Tobit stage 1 + seed averaging.

Composes three measured changes without editing anyone else's module:

  * `cross_cell_w=0.25` and `detector_gamma=0.25` -- already in
    `structure_specialists` (EXP-014, EXP-015);
  * a Tobit stage-1 objective at `floor_pad=0.1` (EXP-018, +0.143, 4/4 seeds);
  * averaging over `n_seeds` model seeds in log2 space (EXP-016, +0.097, 4/4).

The Tobit objective is applied by swapping the module's stage-1 factories inside
a context manager and restoring them after, so `structure_specialists.py` is
untouched and the default path is unaffected.

Why the floor matters, which is not where the idea was aimed: the two assays
bottom out at different levels -- myotubes at -7.33, T cells at -8.49. Squared
error fits each floor as though it were a measurement, so for a floored sequence
the predicted myotube-minus-T-cell difference is set partly by where each assay
stopped rather than by biology. Block 4 scores all 1,686 rows and 15 % of
myotube rows are floored. 93 % of EXP-018's gain is in block 4.

Cost at submission time is modest: the ViennaRNA fold dominates and is cached
per guid, so averaging adds model-fitting time only.
"""

from __future__ import annotations

import contextlib

import numpy as np
import pandas as pd

from ..scoring import CELL_TYPES
from . import structure_specialists as ss

FLOOR_PAD = 0.1
"""Fraction of the pile-up above the minimum treated as below detection.
0.1 catches 5.3 % of myotube rows. EXP-018 measured a monotone decline above
this: 0.3 gives -0.116 and 0.5 gives -0.423, so do not raise it."""

N_SEEDS = 3
"""Averaging three model seeds. Not for the CV mean -- EXP-019 measured the
combination at +0.155 against Tobit alone at +0.143, a difference of +0.012 with
sd 0.038 over 2/4 seeds, i.e. noise. It is here because the submission is a
SINGLE DRAW: averaging narrows the spread of the one realisation that gets
graded, which a cross-validated mean cannot see."""
BASE = dict(use_xgb=True, cross_cell_w=0.25, detector_gamma=0.25)


@contextlib.contextmanager
def _tobit_stage1(floor_pad: float):
    """Swap stage-1 factories for Tobit ones; stage 2 is fitted on actives and
    nowhere near the floor, so it is left alone."""
    if floor_pad <= 0:
        yield
        return
    from .tobit import TobitLGBM

    names = [n for n in ("_lgbm_s1", "_hgb_s1") if hasattr(ss, n)]
    saved = {n: getattr(ss, n) for n in names}
    try:
        for n in names:
            setattr(ss, n, lambda *a, _p=floor_pad, **k: TobitLGBM(floor_pad=_p))
        yield
    finally:
        for n, fn in saved.items():
            setattr(ss, n, fn)


def predict_fn(
    train: pd.DataFrame,
    test: pd.DataFrame,
    *,
    floor_pad: float = FLOOR_PAD,
    n_seeds: int = N_SEEDS,
    **kw,
) -> pd.DataFrame:
    """Conforms to `ires.validation.PredictFn`.

    `floor_pad=0, n_seeds=1` recovers `structure_specialists.predict_fn` under
    `BASE` bit-for-bit -- that is, with the detector and XGBoost stage 2 still
    on, because those are already on main. It is NOT `two_stage_struct_cc`,
    which has both off.
    """
    cfg = {**BASE, **kw}
    original = ss.SEED
    total = None
    try:
        with _tobit_stage1(floor_pad):
            for i in range(n_seeds):
                ss.SEED = original + i * 1009
                pred = ss.predict_fn(train, test, **cfg)
                log2 = np.log2(pred[[f"rel_{c}" for c in CELL_TYPES]].to_numpy(float))
                total = log2 if total is None else total + log2
    finally:
        ss.SEED = original

    out = pd.DataFrame({"guid": test["guid"].to_numpy()})
    for j, cell in enumerate(CELL_TYPES):
        out[f"rel_{cell}"] = np.clip(np.power(2.0, total[:, j] / n_seeds), 1e-6, None)
    return out
