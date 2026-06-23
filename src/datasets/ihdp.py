"""IHDP covariates loader (econml-bundled) + semi-synthetic two-domain generator."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class IHDPSplit:
    """Deterministic feature split into shared (Z), RCT-only (U), and OS-only (V)."""

    z_idx: np.ndarray
    u_idx: np.ndarray
    v_idx: np.ndarray


def load_ihdp_covariates(*, drop_intercept: bool = True) -> np.ndarray:
    """
    Load IHDP covariates bundled with econml.

    econml returns X with an intercept column (all ones) as the first column.
    By default, we drop it for numerical stability.
    """
    from econml.data import dgps

    _, X = dgps._process_ihdp_sim_data()
    X = np.asarray(X, dtype=float)
    if drop_intercept and X.shape[1] >= 1 and np.allclose(X[:, 0], 1.0):
        X = X[:, 1:]
    return X


def default_ihdp_split(n_features: int) -> IHDPSplit:
    """
    Deterministic split used in the benchmark:
    - Z (shared): first 10 columns
    - U (RCT-only): next 8 columns
    - V (OS-only): remaining columns
    """
    if n_features < 25:
        raise ValueError(f"Expected at least 25 IHDP features after preprocessing, got {n_features}")

    z_idx = np.arange(0, 10)
    u_idx = np.arange(10, 18)
    v_idx = np.arange(18, n_features)
    return IHDPSplit(z_idx=z_idx, u_idx=u_idx, v_idx=v_idx)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-x))


def generate_ihdp_domains(
    *,
    n_o: int,
    n_r: int,
    shift_magnitude: float = 0.5,
    noise_std: float = 1.0,
    seed: int = 0,
    drop_intercept: bool = True,
) -> tuple[dict, dict, np.ndarray, dict]:
    """
    Build OS + RCT datasets from real IHDP covariates with covariate mismatch.

    Observed covariates:
    - OS: (Z, V)
    - RCT: (U, Z)

    Treatment:
    - OS: confounded via logistic model on Z
    - RCT: randomized (p=0.5)

    Outcomes:
    - Shared baseline m(Z, V, U) enters both arms.
    - Treatment effect τ(Z, U) depends only on (Z, U) so the estimand is well-defined.
    - RCT outcomes include an arm-specific Z-only shift to induce domain shift / negative transfer.
    """
    rng = np.random.default_rng(seed)
    X_base = load_ihdp_covariates(drop_intercept=drop_intercept)
    split = default_ihdp_split(X_base.shape[1])

    n_base = X_base.shape[0]
    idx_os = rng.choice(n_base, size=n_o, replace=True)
    idx_rct = rng.choice(n_base, size=n_r, replace=True)

    X_os_full = X_base[idx_os]
    X_rct_full = X_base[idx_rct]

    Z_os = X_os_full[:, split.z_idx]
    U_os = X_os_full[:, split.u_idx]
    V_os = X_os_full[:, split.v_idx]

    Z_rct = X_rct_full[:, split.z_idx]
    U_rct = X_rct_full[:, split.u_idx]
    V_rct_hidden = X_rct_full[:, split.v_idx]

    # OS treatment assignment confounded by Z.
    gamma = rng.standard_normal(Z_os.shape[1]) / np.sqrt(max(Z_os.shape[1], 1))
    p_os = _sigmoid(Z_os @ gamma)
    A_os = 2 * rng.binomial(1, p_os) - 1

    # RCT randomized.
    A_rct = 2 * rng.binomial(1, 0.5, n_r) - 1

    # Baseline outcome model uses all covariates (some are hidden by design).
    beta_z = rng.standard_normal(Z_os.shape[1]) / np.sqrt(max(Z_os.shape[1], 1))
    beta_u = rng.standard_normal(U_os.shape[1]) / np.sqrt(max(U_os.shape[1], 1))
    beta_v = rng.standard_normal(V_os.shape[1]) / np.sqrt(max(V_os.shape[1], 1))
    w_sin = rng.standard_normal(Z_os.shape[1]) / np.sqrt(max(Z_os.shape[1], 1))

    def baseline(Z: np.ndarray, U: np.ndarray, V: np.ndarray) -> np.ndarray:
        return (
            0.7 * (Z @ beta_z)
            + 0.5 * (U @ beta_u)
            + 0.5 * (V @ beta_v)
            + 0.2 * np.sin(Z @ w_sin)
        )

    # Treatment effect depends only on (Z, U) by construction (benchmark estimand).
    w_tau_z = rng.standard_normal(Z_os.shape[1]) / np.sqrt(max(Z_os.shape[1], 1))
    w_tau_u = rng.standard_normal(U_os.shape[1]) / np.sqrt(max(U_os.shape[1], 1))

    def tau(Z: np.ndarray, U: np.ndarray) -> np.ndarray:
        lin = 0.6 * (Z @ w_tau_z) + 0.6 * (U @ w_tau_u)
        nonlin = 0.3 * np.tanh(Z[:, 0] + U[:, 0])
        return lin + nonlin

    mu0_os = baseline(Z_os, U_os, V_os)
    tau_os = tau(Z_os, U_os)
    mu1_os = mu0_os + tau_os

    mu0_rct = baseline(Z_rct, U_rct, V_rct_hidden)
    tau_rct = tau(Z_rct, U_rct)
    mu1_rct = mu0_rct + tau_rct

    # Arm-specific shift for RCT units (Z-only), changes CATE.
    shift_dim = min(3, Z_rct.shape[1])
    if shift_dim > 0:
        delta_shift_1 = shift_magnitude * (Z_rct[:, :shift_dim] @ rng.standard_normal(shift_dim))
        delta_shift_0 = shift_magnitude * (Z_rct[:, :shift_dim] @ rng.standard_normal(shift_dim))
    else:
        delta_shift_1 = np.zeros(n_r, dtype=float)
        delta_shift_0 = np.zeros(n_r, dtype=float)

    mu1_rct_obs = mu1_rct + delta_shift_1
    mu0_rct_obs = mu0_rct + delta_shift_0
    tau_true = (mu1_rct_obs - mu0_rct_obs).astype(float)

    Y_os = np.where(A_os == 1, mu1_os, mu0_os) + noise_std * rng.standard_normal(n_o)
    Y_rct = np.where(A_rct == 1, mu1_rct_obs, mu0_rct_obs) + noise_std * rng.standard_normal(n_r)

    os_data = {"Z": Z_os, "V": V_os, "A": A_os, "Y": Y_os}
    rct_data = {"Z": Z_rct, "U": U_rct, "A": A_rct, "Y": Y_rct, "V_hidden": V_rct_hidden}
    meta = {
        "split": split,
        "gamma": gamma,
        "beta_z": beta_z,
        "beta_u": beta_u,
        "beta_v": beta_v,
        "w_tau_z": w_tau_z,
        "w_tau_u": w_tau_u,
        "delta_shift_1": delta_shift_1,
        "delta_shift_0": delta_shift_0,
    }
    return os_data, rct_data, tau_true, meta

