"""The invariances ADR-0008 and ADR-0009 rely on, pinned as tests.

Both proposals rest on a claim about the scoring formulas: a transform that
preserves each cell type's ordering cannot move blocks 1 and 2, and shrinking
toward kappa with one shared factor cannot move block 4 either. If either
claim ever stops holding, a sweep that looks free starts quietly costing
points, and nothing else in the suite would notice.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ires.calibration import shrink_to_kappa
from ires.scoring import CELL_TYPES, KAPPA, score


@pytest.fixture
def truth_and_predictions() -> tuple[pd.DataFrame, pd.DataFrame]:
    """A small labelled set and a predictor with real but imperfect signal."""
    rng = np.random.default_rng(20260101)
    n = 300
    truth = {"guid": [f"g{i}" for i in range(n)]}
    predictions = {"guid": truth["guid"]}
    for offset, cell in enumerate(CELL_TYPES):
        y = rng.normal(-0.5 + offset * 0.5, 1.5, n)
        truth[f"log2_{cell}"] = y
        predictions[f"rel_{cell}"] = np.exp2(0.6 * y + rng.normal(0, 0.8, n))
    return pd.DataFrame(truth), pd.DataFrame(predictions)


@pytest.mark.parametrize("s", [0.05, 0.5, 1.0, 1.7])
def test_kappa_shrinkage_moves_only_block_3(truth_and_predictions, s):
    truth, predictions = truth_and_predictions
    before = score(truth, predictions)
    after = score(truth, shrink_to_kappa(predictions, s))

    assert after.s1 == pytest.approx(before.s1, abs=1e-12)
    assert after.s2 == pytest.approx(before.s2, abs=1e-12)
    assert after.s4 == pytest.approx(before.s4, abs=1e-12)


def test_shrinkage_pulls_rmse_toward_the_constant_predictor(truth_and_predictions):
    truth, predictions = truth_and_predictions
    collapsed = score(truth, shrink_to_kappa(predictions, 1e-6))
    for cell in CELL_TYPES:
        actives = truth[f"log2_{cell}"][truth[f"log2_{cell}"] > 0]
        constant_rmse = float(np.sqrt(np.mean((actives - KAPPA[cell]) ** 2)))
        assert collapsed.per_celltype.loc[cell, "rmse"] == pytest.approx(
            constant_rmse, abs=1e-6
        )


@pytest.mark.parametrize("s", [0.0, -1.0, np.inf, np.nan])
def test_shrinkage_rejects_a_factor_that_is_not_positive_and_finite(
    truth_and_predictions, s
):
    _, predictions = truth_and_predictions
    with pytest.raises(ValueError):
        shrink_to_kappa(predictions, s)


def test_delta_reconciliation_preserves_within_cell_order(truth_and_predictions):
    """ADR-0009's monotone projection: same ranks per cell, different spacing."""
    from ires.models.delta_heads import _isotonic

    rng = np.random.default_rng(7)
    base = rng.normal(size=400)
    noisy = base + rng.normal(0, 2.0, 400)

    projected = _isotonic(base, noisy)

    assert np.array_equal(np.argsort(projected), np.argsort(base))
    assert len(np.unique(projected)) == len(projected), "ties would cost rank points"


def test_detector_blend_is_inert_at_gamma_zero():
    """ADR-0010: gamma = 0 must leave stage 1 exactly as `two_stage` left it."""
    import numpy as np

    from ires.features.kmers import build_features, kmer_matrix
    from ires.models.detect_classifier import DetectorCell
    from ires.models.two_stage import TwoStageCell

    rng = np.random.default_rng(3)
    sequences = ["".join(rng.choice(list("ACGT"), size=240)) for _ in range(120)]
    x = build_features(sequences, kmax=3)
    k = kmer_matrix(sequences, 5)
    y = rng.normal(0, 1.5, len(sequences))

    plain = TwoStageCell().fit(x, k, y).predict(x, k)[0]
    inert = DetectorCell(gamma=0.0).fit(x, k, y).predict(x, k)[0]
    assert np.allclose(plain, inert)

    blended = DetectorCell(gamma=0.5).fit(x, k, y).predict(x, k)[0]
    assert not np.allclose(plain, blended), "gamma = 0.5 should change stage 1"


def test_detector_falls_back_when_a_fold_has_one_class():
    """A classifier cannot be fitted on one class; stage 1 alone is the answer."""
    import numpy as np

    from ires.features.kmers import build_features, kmer_matrix
    from ires.models.detect_classifier import DetectorCell

    rng = np.random.default_rng(11)
    sequences = ["".join(rng.choice(list("ACGT"), size=200)) for _ in range(60)]
    x = build_features(sequences, kmax=3)
    k = kmer_matrix(sequences, 5)
    all_inactive = np.full(len(sequences), -1.0)

    model = DetectorCell(gamma=0.5).fit(x, k, all_inactive)
    assert model.has_clf is False
    assert np.all(np.isfinite(model.predict(x, k)[0]))
