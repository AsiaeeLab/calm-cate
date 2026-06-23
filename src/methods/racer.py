"""RACER: RCT-only augmented CATE estimation."""

from __future__ import annotations

import numpy as np

from ..utils import (
    concat_uz,
    doubly_robust_pseudo,
    fit_arm_models,
    fit_regressor,
    make_folds,
    predict_arm_models,
)


def estimate(
    os_data,
    rct_data,
    *,
    n_folds: int = 5,
    random_state: int = 0,
    arm_alpha: float = 0.5,
    cate_alpha: float = 0.02,
):
    del os_data
    X = concat_uz(rct_data)
    A = rct_data["A"]
    Y = rct_data["Y"]

    pseudo = np.zeros(X.shape[0], dtype=float)
    folds = make_folds(X.shape[0], n_folds=n_folds, seed=random_state)

    for k, (tr, va) in enumerate(folds):
        arm_models = fit_arm_models(
            X[tr],
            A[tr],
            Y[tr],
            kind="ridge",
            alpha=arm_alpha,
            random_state=random_state + k,
        )
        mu1_val, mu0_val = predict_arm_models(arm_models, X[va])
        pseudo[va] = doubly_robust_pseudo(Y[va], A[va], mu1_val, mu0_val, p1=0.5)

    tau_hat = np.zeros(X.shape[0], dtype=float)
    for k, (tr, va) in enumerate(folds):
        cate_model = fit_regressor(
            X[tr],
            pseudo[tr],
            kind="lasso",
            alpha=cate_alpha,
            random_state=random_state + 100 + k,
        )
        tau_hat[va] = cate_model.predict(X[va])

    return tau_hat
