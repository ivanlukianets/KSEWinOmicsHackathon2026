"""Predict the cell-type difference directly, then reconcile. ADR-0009.

Block 4 is 21 points and ranks `delta = log2_a - log2_b`. `two_stage` never
models a difference: it fits three heads independently and subtracts them, so
the quantity being scored carries the noise of both heads at once.

This module fits one GBM per pair on the measured difference, then nudges the
three base predictions toward satisfying those differences:

    q_c = p_c + lam * mean over pairs touching c of (predicted delta - current delta)

`lam = 0` is the base model untouched; `lam = 1` is one full Jacobi step toward
the pairwise constraints. The overall level is left alone -- block 4 only ranks
differences -- but the **within-cell** ordering does move, so blocks 1 and 2 are
not invariant here and have to be measured, not assumed.

Built on top of Andris's `two_stage` without editing it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from scipy.stats import rankdata
from sklearn.isotonic import IsotonicRegression

from ..features.kmers import build_features
from ..scoring import KAPPA, PAIRS
from .two_stage import CELLS, _gbm, predict_fn_clustered


def _isotonic(order_by: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Closest values to `values` that are non-decreasing in `order_by`.

    This is what keeps blocks 1 and 2 safe: they are rank statistics within a
    cell type, so any reordering costs points, but the *spacing* between
    consecutive predictions is free. Block 4 ranks differences, and spacing is
    exactly what moves those. So the delta heads are allowed to stretch and
    compress each cell's scale, and nothing else.
    """
    model = IsotonicRegression(increasing=True, out_of_bounds="clip")
    fitted = model.fit_transform(rankdata(order_by, method="ordinal"), values)

    # Isotonic regression answers with flat runs, and a flat run is a tie.
    # Ties cost AUPRC and Spearman, which is the thing this was protecting, so
    # a negligible slope in the original prediction restores a strict order
    # without moving any value enough to matter.
    spread = float(np.ptp(fitted)) or 1.0
    nudge = order_by - float(np.mean(order_by))
    return fitted + 1e-9 * spread * nudge / (float(np.std(nudge)) or 1.0)


def predict_fn(train: pd.DataFrame, test: pd.DataFrame, *, lam: float = 0.5,
               monotone: bool = True, sweeps: int = 3) -> pd.DataFrame:
    """`two_stage_cw`, reconciled against three directly fitted delta heads.

    With `monotone=True` each sweep is projected back onto the base model's
    within-cell ordering, so blocks 1 and 2 are protected by construction.
    """
    base = predict_fn_clustered(train, test)
    p = {c: np.log2(base[f"rel_{c}"].to_numpy(float)) for c in CELLS}

    x_train = build_features(train["sequence"].astype(str).str.upper().tolist(), kmax=4)
    x_test = build_features(test["sequence"].astype(str).str.upper().tolist(), kmax=4)

    delta_pred = {}
    for a, b in PAIRS:
        y_a = train[f"log2_{a}"].to_numpy(float)
        y_b = train[f"log2_{b}"].to_numpy(float)
        both = ~np.isnan(y_a) & ~np.isnan(y_b)
        model = _gbm(1).fit(x_train[both], (y_a - y_b)[both])
        delta_pred[(a, b)] = model.predict(x_test)

    adjusted = dict(p)
    for _ in range(sweeps if monotone else 1):
        step = {}
        for cell in CELLS:
            residuals = []
            for (a, b), predicted in delta_pred.items():
                current = adjusted[a] - adjusted[b]
                if cell == a:
                    residuals.append(predicted - current)
                elif cell == b:
                    residuals.append(current - predicted)
            step[cell] = adjusted[cell] + lam * np.mean(residuals, axis=0)
        adjusted = ({c: _isotonic(p[c], step[c]) for c in CELLS}
                    if monotone else step)

    out = {"guid": test["guid"].to_numpy()}
    for cell in CELLS:
        ratio = np.power(2.0, adjusted[cell])
        ratio = np.where(np.isfinite(ratio), ratio, 2.0 ** KAPPA[cell])
        out[f"rel_{cell}"] = np.clip(ratio, 1e-6, None)
    return pd.DataFrame(out)
