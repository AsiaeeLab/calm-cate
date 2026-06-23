"""MR-OSCAR: imputation-based R-OSCAR baseline."""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import Ridge

from ..calibration import calibrate_and_blend
from ..utils import (
    concat_uz,
    concat_zv,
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
    impute_alpha: float = 1.0,
    os_alpha: float = 0.6,
    cate_alpha: float = 0.02,
):
    X_rct = concat_uz(rct_data)
    Z_rct = rct_data["Z"]
    A_rct = rct_data["A"]
    Y_rct = rct_data["Y"]

    Z_os = os_data["Z"]
    V_os = os_data["V"]
    A_os = os_data["A"]
    Y_os = os_data["Y"]

    imputer = Ridge(alpha=impute_alpha)
    imputer.fit(Z_os, V_os)
    V_hat_all = imputer.predict(Z_rct)
    X_rct_zvhat_all = np.hstack([Z_rct, V_hat_all])

    X_os_zv = concat_zv(os_data)
    os_arm_models = fit_arm_models(
        X_os_zv,
        A_os,
        Y_os,
        kind="ridge",
        alpha=os_alpha,
        random_state=random_state,
        rct_fallback=(X_rct_zvhat_all, A_rct, Y_rct),
    )

    pseudo = np.zeros(X_rct.shape[0], dtype=float)
    folds = make_folds(X_rct.shape[0], n_folds=n_folds, seed=random_state)

    for k, (tr, va) in enumerate(folds):
        base_mu1_train, base_mu0_train = predict_arm_models(os_arm_models, X_rct_zvhat_all[tr])
        base_mu1_val, base_mu0_val = predict_arm_models(os_arm_models, X_rct_zvhat_all[va])

        mu1_val, mu0_val = calibrate_and_blend(
            X_train=X_rct[tr],
            X_val=X_rct[va],
            A_train=A_rct[tr],
            Y_train=Y_rct[tr],
            base_mu1_train=base_mu1_train,
            base_mu0_train=base_mu0_train,
            base_mu1_val=base_mu1_val,
            base_mu0_val=base_mu0_val,
            random_state=random_state + k,
            blend_bias=0.0,
        )

        pseudo[va] = doubly_robust_pseudo(Y_rct[va], A_rct[va], mu1_val, mu0_val, p1=0.5)

    tau_hat = np.zeros(X_rct.shape[0], dtype=float)
    for k, (tr, va) in enumerate(folds):
        cate_model = fit_regressor(
            X_rct[tr],
            pseudo[tr],
            kind="lasso",
            alpha=cate_alpha,
            random_state=random_state + 100 + k,
        )
        tau_hat[va] = cate_model.predict(X_rct[va])

    return tau_hat
