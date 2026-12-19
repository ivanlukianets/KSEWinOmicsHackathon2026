"""Shrinkage of log2 predictions toward the per-cell training mean `kappa`.

Proposed in ADR-0008; read that before using this.

    pred'_c = kappa_c + s * (pred_c - kappa_c)

With ONE shared `s`, this moves block 3 and nothing else:

- blocks 1 and 2 are rank statistics within a cell type, and for `s > 0` the
  map is strictly increasing, so every rank is unchanged;
- block 4 ranks `delta = y_a - y_b`, and the map sends it to
  `s * delta + (kappa_a - kappa_b) * (1 - s)` -- an increasing affine function
  of `delta`, so its ranks are unchanged too.

The per-cell *centre* is what makes this different from ADR-0004's global
multiplicative scale, which shrinks toward log2 = 0 instead of toward the
activity the magnitude block is actually calibrated against. A per-cell *scale*
remains forbidden: it breaks the block 4 invariance above and cost 2.28 points
when ADR-0004 measured it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .scoring import CELL_TYPES, KAPPA
from .validation import PredictFn


def shrink_to_kappa(predictions: pd.DataFrame, s: float) -> pd.DataFrame:
    """Return a copy of a submission frame with log2 ratios shrunk toward kappa.

    `s = 1` is the identity; `s = 0` collapses every prediction onto the
    constant kappa predictor, whose RMSE is the ceiling block 3 pays from.
    """
    if not np.isfinite(s) or s <= 0:
        raise ValueError(f"s must be finite and strictly positive, got {s!r}")

    out = predictions.copy()
    for cell in CELL_TYPES:
        column = f"rel_{cell}"
        log2_pred = np.log2(predictions[column].to_numpy(dtype=float))
        out[column] = np.exp2(KAPPA[cell] + s * (log2_pred - KAPPA[cell]))
    return out


def calibrated(base: PredictFn, s: float) -> PredictFn:
    """Wrap a predictor so its output is shrunk toward kappa by `s`."""

    def predict_fn(train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
        return shrink_to_kappa(base(train, test), s)

    return predict_fn
