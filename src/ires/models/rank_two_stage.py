"""Stage 2 fitted on ranks instead of log2 values. Proposed in ADR-0009.

Block 2 scores Spearman among true actives -- a rank statistic -- but
`two_stage`'s stage 2 minimises squared error on raw log2. With 207 actives in
myotubes, that loss is dominated by the tail: a handful of strong actives set
the fit while the ordering of the rest, which is all block 2 pays for, is
collateral.

The model is Andris's, unchanged; only stage 2's target is replaced by the
rank-normal scores of the same values. Nothing else can shift, because
`TwoStageCell.stage2` z-scores stage 2's output before using it -- the blend
only ever sees the ordering stage 2 produces, never its units.

`src/ires/models/two_stage.py` is Andris's file and is not edited here: this
module imports from it. If the experiment holds up, the clean landing is a
`cell_cls` argument on his `predict_fn`, which is his call to make.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata

from ..features.kmers import build_features, kmer_matrix
from ..scoring import KAPPA
from .two_stage import (
    CELLS,
    TwoStageCell,
    _gbm,
    _z,
    blend,
    calibrate,
    load_config,
)


def rank_normal(values: np.ndarray) -> np.ndarray:
    """Van der Waerden scores: ranks mapped onto a normal, ties averaged.

    Plain ranks would do for the ordering, but a uniform target makes the
    tree's leaf means equally spaced, which flattens the resolution at the top
    of the range -- exactly where the actives that matter sit.
    """
    ranks = rankdata(values, method="average")
    return norm.ppf(ranks / (len(values) + 1.0))


class RankStage2Cell(TwoStageCell):
    """`TwoStageCell` with stage 2 refitted on rank-normal targets."""

    def fit(self, X, K, y, groups=None):
        super().fit(X, K, y, groups=groups)
        if self.has2:
            active = ~np.isnan(y) & (y > 0)
            self.m2 = _gbm(2).fit(X[active], rank_normal(y[active]))
        return self


class TransferStage2Cell(TwoStageCell):
    """Stage 2 trained on this cell type's actives plus another's, down-weighted.

    Myotubes have 207 actives and T cells 300, and the two agree at Spearman
    +0.744 over all measured sequences. Fitting them separately throws that
    away. Targets are z-scored per source before pooling, because the two cell
    types have different means and spreads and only the ordering is used --
    `TwoStageCell.stage2` z-scores stage 2's output anyway.

    Hepatocytes are never pooled with either: they run at -0.36 / -0.38 against
    the other two, so their actives are evidence about a different ordering.
    """

    def __init__(self, aux: list[tuple[np.ndarray, np.ndarray]] | None = None,
                 aux_weight: float = 0.5, k: int = 5):
        super().__init__(k)
        self.aux = aux or []
        self.aux_weight = aux_weight

    def fit(self, X, K, y, groups=None):
        super().fit(X, K, y, groups=groups)
        if self.has2 and self.aux:
            active = ~np.isnan(y) & (y > 0)
            blocks_x = [X[active]]
            blocks_y = [_z(y[active])]
            weights = [np.ones(int(active.sum()))]
            for x_aux, y_aux in self.aux:
                blocks_x.append(x_aux)
                blocks_y.append(_z(y_aux))
                weights.append(np.full(len(y_aux), self.aux_weight))
            self.m2 = _gbm(2).fit(
                np.vstack(blocks_x), np.concatenate(blocks_y),
                sample_weight=np.concatenate(weights),
            )
        return self


#: Which cell type's actives are pooled into which. ADR-0009.
TRANSFER_FROM = {"mtubes": ("tcell",), "tcell": ("mtubes",), "hepa": ()}


def transfer_factory(aux_weight: float = 0.5, transfer_from: dict | None = None):
    """Build the `make_cell` callable that pools actives per `transfer_from`."""
    sources = TRANSFER_FROM if transfer_from is None else transfer_from

    def make_cell(cell: str, actives: dict) -> TwoStageCell:
        aux = [actives[src] for src in sources.get(cell, ()) if src in actives]
        return TransferStage2Cell(aux=aux, aux_weight=aux_weight)

    return make_cell


def predict_fn(
    train: pd.DataFrame,
    test: pd.DataFrame,
    *,
    make_cell: Callable[[str, dict], TwoStageCell] = lambda cell, actives: RankStage2Cell(),
    exclude_cluster_mates: bool = True,
) -> pd.DataFrame:
    """Andris's `two_stage` pipeline with a different stage-2 cell class.

    `make_cell(cell, actives)` builds the per-cell model; `actives` maps each
    cell type to its `(features, log2)` of training actives, so a variant can
    borrow another cell type's rows. Defaults to `exclude_cluster_mates=True`
    -- ADR-0005 settled that, and `two_stage_cw` is the honest baseline.
    """
    config = load_config()
    seq_train = train["sequence"].astype(str).str.upper().tolist()
    seq_test = test["sequence"].astype(str).str.upper().tolist()

    x_train, k_train = build_features(seq_train, kmax=4), kmer_matrix(seq_train, 5)
    x_test, k_test = build_features(seq_test, kmax=4), kmer_matrix(seq_test, 5)
    groups = train["cluster"].to_numpy() if exclude_cluster_mates else None

    labels = {c: train[f"log2_{c}"].to_numpy(float) for c in CELLS}
    actives = {}
    for cell, y in labels.items():
        mask = ~np.isnan(y) & (y > 0)
        actives[cell] = (x_train[mask], y[mask])

    log2_pred = {}
    for cell in CELLS:
        params = config["params"][cell]
        model = make_cell(cell, actives).fit(
            x_train, k_train, labels[cell], groups=groups
        )
        p1, zg, zk = model.predict(x_test, k_test)
        p2 = model.stage2(zg, zk, params["kw"])
        log2_pred[cell] = blend(p1, p2, params["alpha"], params["q"], params["width"])

    calibrated = calibrate(log2_pred, KAPPA, config["scale"])

    out = {"guid": test["guid"].to_numpy()}
    for cell in CELLS:
        ratio = np.power(2.0, np.asarray(calibrated[cell], float))
        ratio = np.where(np.isfinite(ratio), ratio, 2.0 ** KAPPA[cell])
        out[f"rel_{cell}"] = np.clip(ratio, 1e-6, None)
    return pd.DataFrame(out)
