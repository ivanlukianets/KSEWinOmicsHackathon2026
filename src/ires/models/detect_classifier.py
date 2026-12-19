"""A dedicated detector blended into stage 1. Proposed in ADR-0010.

Block 1 is AUPRC: it asks only how well actives are ranked above inactives.
Stage 1 answers it with a regressor on log2 over all rows, whose squared loss
is set by the inactive mass -- 88 % of rows in myotubes. A classifier fitted on
the binary label with balanced class weights optimises the ordering that block
1 actually pays for.

The classifier is blended into stage 1 in z-space and rescaled back to stage
1's own mean and spread, so the gate quantiles in `blend` keep their meaning
and nothing downstream has to be retuned.

Each cell type keeps its own labels. Borrowing another cell type's score is
measured in EXP-009 and loses more on block 4 than it gains here.

Built on Andris's `two_stage` without editing it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from .rank_two_stage import predict_fn as _pipeline
from .two_stage import TwoStageCell, _z


def _classifier() -> HistGradientBoostingClassifier:
    """Shallower and more regularised than stage 1: 207 positives in myotubes."""
    return HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.06, max_leaf_nodes=15,
        min_samples_leaf=20, l2_regularization=1.0,
        class_weight="balanced", random_state=0,
    )


class DetectorCell(TwoStageCell):
    """`TwoStageCell` with a binary detector rank-blended into stage 1."""

    def __init__(self, gamma: float = 0.5, k: int = 5):
        super().__init__(k)
        self.gamma = gamma

    def fit(self, X, K, y, groups=None):
        super().fit(X, K, y, groups=groups)
        measured = ~np.isnan(y)
        labels = (y[measured] > 0).astype(int)
        # A single-class fold would make the classifier meaningless, and the
        # fallback -- stage 1 alone -- is exactly right there.
        self.has_clf = bool(0 < labels.sum() < len(labels))
        if self.has_clf:
            self.clf = _classifier().fit(X[measured], labels)
        return self

    def predict(self, X, K):
        p1, zg, zk = super().predict(X, K)
        if not self.has_clf or self.gamma <= 0:
            return p1, zg, zk

        margin = self.clf.decision_function(X)
        mixed = _z((1 - self.gamma) * _z(p1) + self.gamma * _z(margin))
        return float(np.mean(p1)) + float(np.std(p1)) * mixed, zg, zk


def detector_factory(gamma: float = 0.5):
    def make_cell(cell: str, actives: dict) -> TwoStageCell:
        return DetectorCell(gamma=gamma)

    return make_cell


def predict_fn(train: pd.DataFrame, test: pd.DataFrame, *,
               gamma: float = 0.5) -> pd.DataFrame:
    """`two_stage_cw` with the detector blended into stage 1 at weight `gamma`."""
    return _pipeline(train, test, make_cell=detector_factory(gamma))


