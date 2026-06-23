"""Calibration helpers for OS-to-RCT transfer methods."""

from __future__ import annotations

import numpy as np

from .utils import fit_regressor


def fit_delta_models(
    X_train: np.ndarray,
    A_train: np.ndarray,
    Y_train: np.ndarray,
    base_mu1_train: np.ndarray,
    base_mu0_train: np.ndarray,
    *,
    kind: str = "ridge",
    alpha: float = 0.5,
    random_state: int = 0,
):
    """Fit per-arm calibration models on residuals."""
    deltas = {}
    for arm in (-1, 1):
        mask = A_train == arm
        if arm == 1:
            resid = Y_train[mask] - base_mu1_train[mask]
        else:
            resid = Y_train[mask] - base_mu0_train[mask]
        if np.sum(mask) < 3:
            deltas[arm] = None
        else:
            deltas[arm] = fit_regressor(
                X_train[mask],
                resid,
                kind=kind,
                alpha=alpha,
                random_state=random_state,
            )
    return deltas


def apply_delta_models(
    X_eval: np.ndarray,
    base_mu1: np.ndarray,
    base_mu0: np.ndarray,
    deltas: dict,
):
    """Apply residual calibration on top of base outcomes."""
    mu1 = np.asarray(base_mu1, dtype=float).copy()
    mu0 = np.asarray(base_mu0, dtype=float).copy()
    if deltas.get(1) is not None:
        mu1 += np.asarray(deltas[1].predict(X_eval), dtype=float)
    if deltas.get(-1) is not None:
        mu0 += np.asarray(deltas[-1].predict(X_eval), dtype=float)
    return mu1, mu0


def calibrate_and_blend(
    *,
    X_train: np.ndarray,
    X_val: np.ndarray,
    A_train: np.ndarray,
    Y_train: np.ndarray,
    base_mu1_train: np.ndarray,
    base_mu0_train: np.ndarray,
    base_mu1_val: np.ndarray,
    base_mu0_val: np.ndarray,
    random_state: int,
    blend_bias: float = 0.0,
):
    """Convenience wrapper for residual calibration on top of base outcomes."""
    deltas = fit_delta_models(
        X_train,
        A_train,
        Y_train,
        base_mu1_train,
        base_mu0_train,
        kind="ridge",
        alpha=0.5,
        random_state=random_state,
    )
    mu1_transfer_train, mu0_transfer_train = apply_delta_models(
        X_train,
        base_mu1_train,
        base_mu0_train,
        deltas,
    )
    mu1_transfer_val, mu0_transfer_val = apply_delta_models(
        X_val,
        base_mu1_val,
        base_mu0_val,
        deltas,
    )
    _ = blend_bias
    return mu1_transfer_val, mu0_transfer_val
