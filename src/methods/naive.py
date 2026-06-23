"""Naive RCT-only baseline."""

from __future__ import annotations

import numpy as np

from ..utils import concat_uz, fit_regressor, make_folds


def estimate(os_data, rct_data, *, n_folds: int = 5, random_state: int = 0, lasso_alpha: float = 0.02):
    del os_data
    X = concat_uz(rct_data)
    A = rct_data["A"]
    Y = rct_data["Y"]

    # Naive pseudo-outcome with m(U,Z)=0 and constant propensity 0.5.
    pseudo = (A * Y) / 0.5

    tau_hat = np.zeros(X.shape[0], dtype=float)
    folds = make_folds(X.shape[0], n_folds=n_folds, seed=random_state)
    for k, (tr, va) in enumerate(folds):
        cate_model = fit_regressor(
            X[tr],
            pseudo[tr],
            kind="lasso",
            alpha=lasso_alpha,
            random_state=random_state + k,
        )
        tau_hat[va] = cate_model.predict(X[va])

    return tau_hat
