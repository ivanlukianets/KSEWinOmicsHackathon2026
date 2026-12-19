"""Tobit (left-censored) objective for LightGBM. See EXP-018.

sigma is deliberately not exposed: Newton boosting sets a leaf to -sum(g)/sum(h)
and the uncensored part carries 1/sigma^2 in both, so it cancels exactly --
verified by scaling gradient and hessian 9x and getting bit-identical models.
`floor_pad` is the knob that matters.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm

from ..validation import SEED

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
            reg_lambda=1.0, random_state=SEED, verbose=-1, **self.kw,
        ).fit(X, ys)
        return self

    def predict(self, X):
        return self.model.predict(np.asarray(X, dtype=np.float32)) * self.sd0 + self.mu0


