"""MOSAIC-Lin: supervised linear embedding transfer with calibration."""

from __future__ import annotations

import numpy as np
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from ..calibration import calibrate_and_blend
from ..diagnostics import diagnostics_enabled, write_jsonl
from ..utils import (
    concat_uz,
    doubly_robust_pseudo,
    fit_arm_models,
    fit_regressor,
    make_folds,
    predict_arm_models,
)


def _embedding_bound_terms(H_rct: np.ndarray, H_os: np.ndarray, Z_rct: np.ndarray, Z_os: np.ndarray) -> dict[str, float]:
    """Observable additive terms in Lemma 1's conditional-mean proxy bound."""
    z_scaler = StandardScaler().fit(Z_os)
    Z_os_s = z_scaler.transform(Z_os)
    Z_rct_s = z_scaler.transform(Z_rct)

    z_to_h_os = Ridge(alpha=1.0).fit(Z_os_s, H_os)
    H_os_cond_os = z_to_h_os.predict(Z_os_s)
    H_os_cond_rct = z_to_h_os.predict(Z_rct_s)

    z_to_h_rct = Ridge(alpha=1.0).fit(Z_rct_s, H_rct)
    H_rct_cond = z_to_h_rct.predict(Z_rct_s)

    contrastive = float(np.mean(np.sum((H_rct - H_os_cond_rct) ** 2, axis=1)))
    os_residual = float(np.mean(np.sum((H_os - H_os_cond_os) ** 2, axis=1)))
    rct_residual = float(np.mean(np.sum((H_rct - H_rct_cond) ** 2, axis=1)))
    bound_sum = contrastive + os_residual + rct_residual
    return {
        "proxy_a_contrastive_term": contrastive,
        "proxy_a_os_residual_term": os_residual,
        "proxy_a_rct_residual_term": rct_residual,
        "proxy_a_bound_sum": float(bound_sum),
        "proxy_a_bound_sum_x3": float(3.0 * bound_sum),
    }


def _estimate_impl(
    os_data,
    rct_data,
    *,
    n_folds: int,
    random_state: int,
    embed_dim: int,
    cate_alpha: float,
    write_diagnostics: bool = True,
):
    X_rct = concat_uz(rct_data)
    Z_rct = rct_data["Z"]
    A_rct = rct_data["A"]
    Y_rct = rct_data["Y"]

    Z_os = os_data["Z"]
    V_os = os_data["V"]
    A_os = os_data["A"]
    Y_os = os_data["Y"]

    # Stage 1: outcome-directed linear embedding via PLS.
    X_os_zv = np.hstack([Z_os, V_os])
    scaler_os = StandardScaler().fit(X_os_zv)
    X_os_scaled = scaler_os.transform(X_os_zv)

    d = int(min(max(embed_dim, 1), X_os_zv.shape[1], X_os_zv.shape[0] - 1))
    pls = PLSRegression(n_components=d, scale=False)
    pls.fit(X_os_scaled, Y_os)

    H_os = pls.transform(X_os_scaled)

    # Stage 2: impute V then apply the same supervised projection.
    imputer = Ridge(alpha=1.0)
    imputer.fit(Z_os, V_os)
    V_hat = imputer.predict(Z_rct)
    X_rct_zvhat = np.hstack([Z_rct, V_hat])
    H_rct_all = pls.transform(scaler_os.transform(X_rct_zvhat))

    os_arm_models = fit_arm_models(
        H_os,
        A_os,
        Y_os,
        kind="ridge",
        alpha=0.5,
        random_state=random_state,
        rct_fallback=(H_rct_all, A_rct, Y_rct),
    )

    # Stages 3-4: calibration + CATE regression.
    pseudo = np.zeros(X_rct.shape[0], dtype=float)
    folds = make_folds(X_rct.shape[0], n_folds=n_folds, seed=random_state)
    se_sum = 0.0
    se_n = 0

    for k, (tr, va) in enumerate(folds):
        base_mu1_train, base_mu0_train = predict_arm_models(os_arm_models, H_rct_all[tr])
        base_mu1_val, base_mu0_val = predict_arm_models(os_arm_models, H_rct_all[va])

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

        y_pred = np.where(A_rct[va] == 1, mu1_val, mu0_val)
        resid = y_pred - Y_rct[va]
        se_sum += float(np.sum(resid**2))
        se_n += int(resid.shape[0])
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

    if write_diagnostics and diagnostics_enabled() and "V_hidden" in rct_data:
        V_hidden = np.asarray(rct_data["V_hidden"], dtype=float)
        if V_hidden.shape[0] == Z_rct.shape[0]:
            X_rct_zvtrue = np.hstack([Z_rct, V_hidden])
            H_oracle = pls.transform(scaler_os.transform(X_rct_zvtrue))
            true_rphi2 = float(np.mean(np.sum((H_oracle - H_rct_all) ** 2, axis=1)))
            proxy_terms = _embedding_bound_terms(H_rct_all, H_os, Z_rct, Z_os)

            mu1_os, mu0_os = predict_arm_models(os_arm_models, H_os)
            yhat_os = np.where(A_os == 1, mu1_os, mu0_os)
            os_noise_mse = float(np.mean((Y_os - yhat_os) ** 2))

            mu1_rct, mu0_rct = predict_arm_models(os_arm_models, H_rct_all)
            yhat_rct = np.where(A_rct == 1, mu1_rct, mu0_rct)
            rct_raw_outcome_mse = float(np.mean((Y_rct - yhat_rct) ** 2))
            rct_calibrated_outcome_mse = float(se_sum / max(se_n, 1))

            write_jsonl(
                {
                    "method": "CALM-Lin",
                    "random_state": int(random_state),
                    "true_rphi2": true_rphi2,
                    **proxy_terms,
                    "proxy_a_alignment_loss": proxy_terms["proxy_a_bound_sum"],
                    "proxy_b_cross_source_residual": rct_raw_outcome_mse - os_noise_mse,
                    "proxy_b_raw_cross_source_residual": rct_raw_outcome_mse - os_noise_mse,
                    "proxy_b_calibrated_cross_source_residual": rct_calibrated_outcome_mse - os_noise_mse,
                    "rct_outcome_mse": rct_raw_outcome_mse,
                    "rct_raw_outcome_mse": rct_raw_outcome_mse,
                    "rct_calibrated_outcome_mse": rct_calibrated_outcome_mse,
                    "os_noise_mse": os_noise_mse,
                }
            )

    return tau_hat


def estimate_with_cv(
    os_data,
    rct_data,
    *,
    n_folds: int = 5,
    random_state: int = 0,
    cate_alpha: float = 0.02,
):
    """Wrapper that selects embedding size via quick 3-fold internal CV."""
    best_score = float("inf")
    best_dim = 5

    for d in [3, 5, 8, 10, 15]:
        tau_cv = _estimate_impl(
            os_data,
            rct_data,
            n_folds=3,
            random_state=random_state + 7 * d,
            embed_dim=d,
            cate_alpha=cate_alpha,
            write_diagnostics=False,
        )
        # Proxy score: lower prediction spread is typically a more stable transfer.
        score = float(np.var(tau_cv))
        if score < best_score:
            best_score = score
            best_dim = d

    return _estimate_impl(
        os_data,
        rct_data,
        n_folds=n_folds,
        random_state=random_state,
        embed_dim=best_dim,
        cate_alpha=cate_alpha,
        write_diagnostics=True,
    )


def estimate(
    os_data,
    rct_data,
    *,
    n_folds: int = 5,
    random_state: int = 0,
    embed_dim: int | None = None,
    cate_alpha: float = 0.02,
):
    if embed_dim is None:
        return estimate_with_cv(
            os_data,
            rct_data,
            n_folds=n_folds,
            random_state=random_state,
            cate_alpha=cate_alpha,
        )
    return _estimate_impl(
        os_data,
        rct_data,
        n_folds=n_folds,
        random_state=random_state,
        embed_dim=embed_dim,
        cate_alpha=cate_alpha,
    )
