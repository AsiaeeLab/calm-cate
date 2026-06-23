"""Utilities for cross-fitting, modeling, and evaluation."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Iterable

import numpy as np
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import ElasticNet, Lasso, Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

METHOD_ORDER = [
    "Naive",
    "RACER",
    "SR-OSCAR",
    "MR-OSCAR",
    "CALM-Lin",
    "CALM-NN",
    "HTCE-T",
    "HTCE-DR",
]

METHOD_COLORS = {
    "Naive": "gray",
    "RACER": "black",
    "SR-OSCAR": "blue",
    "MR-OSCAR": "red",
    "CALM-Lin": "green",
    "CALM-NN": "darkgreen",
    "HTCE-T": "orange",
    "HTCE-DR": "darkorange",
}

# Mapping from old CSV method names to current names (avoids re-running experiments).
METHOD_RENAME = {
    "MOSAIC-Lin": "CALM-Lin",
    "MOSAIC-NN": "CALM-NN",
}


@dataclass
class ConstantModel:
    """Fallback model for tiny slices."""

    value: float

    def predict(self, X):
        return np.full(X.shape[0], self.value, dtype=float)


def set_global_seed(seed: int) -> None:
    np.random.seed(seed)


def concat_uz(rct_data: dict) -> np.ndarray:
    return np.hstack([rct_data["U"], rct_data["Z"]])


def concat_zv(os_data: dict) -> np.ndarray:
    return np.hstack([os_data["Z"], os_data["V"]])


def make_folds(n: int, n_folds: int = 5, seed: int = 0) -> list[tuple[np.ndarray, np.ndarray]]:
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=seed)
    idx = np.arange(n)
    return [(tr, va) for tr, va in kf.split(idx)]


def _build_base_estimator(kind: str, alpha: float, random_state: int):
    if kind == "ridge":
        return Ridge(alpha=alpha)
    if kind == "lasso":
        return Lasso(alpha=alpha, max_iter=3000, random_state=random_state)
    if kind == "elastic":
        return ElasticNet(alpha=alpha, l1_ratio=0.5, max_iter=3000, random_state=random_state)
    raise ValueError(f"Unknown estimator kind: {kind}")


def fit_regressor(
    X: np.ndarray,
    y: np.ndarray,
    *,
    kind: str = "ridge",
    alpha: float = 1.0,
    random_state: int = 0,
):
    if X.shape[0] < 3 or np.std(y) < 1e-8:
        return ConstantModel(float(np.mean(y)))

    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("model", _build_base_estimator(kind=kind, alpha=alpha, random_state=random_state)),
        ]
    )
    model.fit(X, y)
    return model


def fit_arm_models(
    X: np.ndarray,
    A: np.ndarray,
    Y: np.ndarray,
    *,
    kind: str = "ridge",
    alpha: float = 1.0,
    random_state: int = 0,
    rct_fallback: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
):
    """Fit per-arm outcome models. Backward-compatible.

    Default behavior (no ``rct_fallback``): if an arm has fewer than 3 patients,
    fall back to a constant-mean predictor and emit a ``UserWarning``. This
    preserves legacy behavior; any downstream method that relied on the silent
    fallback keeps working but now logs a warning so the issue is visible.

    Opt-in behavior (``rct_fallback=(X_rct, A_rct, Y_rct)``): if an arm has
    fewer than 3 patients in the OS data, fit the model on RCT data with the
    matching arm instead. ``X_rct`` must use the same feature transform as
    ``X`` (the caller is responsible for alignment, e.g., imputation /
    projection). This is the OSCAR-as-published path for one-arm OS data.

    Bugfix: 2026-05-03; see BUGFIX_REPORT_2026-05-03.md in repo root.
    """
    models = {}
    for arm in (-1, 1):
        mask = A == arm
        if np.sum(mask) >= 3:
            models[arm] = fit_regressor(
                X[mask],
                Y[mask],
                kind=kind,
                alpha=alpha,
                random_state=random_state,
            )
            continue
        if rct_fallback is not None:
            X_rct, A_rct, Y_rct = rct_fallback
            rct_mask = A_rct == arm
            if np.sum(rct_mask) >= 3:
                models[arm] = fit_regressor(
                    X_rct[rct_mask],
                    Y_rct[rct_mask],
                    kind=kind,
                    alpha=alpha,
                    random_state=random_state,
                )
                continue
            warnings.warn(
                f"fit_arm_models: arm {arm} has < 3 OS patients and rct_fallback "
                f"also has < 3 RCT patients in arm {arm}; falling back to "
                "ConstantModel(mean(Y)).",
                UserWarning,
                stacklevel=2,
            )
        else:
            warnings.warn(
                f"fit_arm_models: arm {arm} has < 3 patients; falling back to "
                "ConstantModel(mean(Y)). This produces silently-degenerate per-arm "
                "models. Pass rct_fallback=(X_rct, A_rct, Y_rct) to fit the missing "
                "arm from RCT data per OSCAR's published design.",
                UserWarning,
                stacklevel=2,
            )
        models[arm] = ConstantModel(float(np.mean(Y)))
    return models


def predict_arm_models(models: dict, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu0 = np.asarray(models[-1].predict(X), dtype=float)
    mu1 = np.asarray(models[1].predict(X), dtype=float)
    return mu1, mu0


def doubly_robust_pseudo(
    Y: np.ndarray,
    A: np.ndarray,
    mu1: np.ndarray,
    mu0: np.ndarray,
    p1: float = 0.5,
) -> np.ndarray:
    p1 = float(np.clip(p1, 1e-3, 1 - 1e-3))
    p0 = 1.0 - p1
    term_t = (A == 1) * (Y - mu1) / p1
    term_c = (A == -1) * (Y - mu0) / p0
    return (mu1 - mu0) + term_t - term_c


def evaluate_cate(
    tau_hat: np.ndarray,
    tau_true: np.ndarray,
    *,
    seed: int = 0,
    bootstrap_B: int = 40,
):
    tau_hat = np.asarray(tau_hat, dtype=float)
    tau_true = np.asarray(tau_true, dtype=float)

    err = tau_hat - tau_true
    rmse = float(np.sqrt(np.mean(err**2)))
    bias = float(np.mean(err))

    # Fast residual bootstrap approximation for per-unit interval coverage.
    rng = np.random.default_rng(seed)
    n = tau_true.shape[0]
    draws = rng.choice(err, size=(bootstrap_B, n), replace=True)
    q_low = np.percentile(draws, 2.5, axis=0)
    q_high = np.percentile(draws, 97.5, axis=0)
    lower = tau_hat - q_high
    upper = tau_hat - q_low
    coverage = float(np.mean((tau_true >= lower) & (tau_true <= upper)))

    return {"rmse": rmse, "bias": bias, "coverage_95": coverage}


def check_finite(df, cols: Iterable[str]) -> None:
    for c in cols:
        arr = np.asarray(df[c].values, dtype=float)
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Column {c} has non-finite values")
