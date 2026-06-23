"""Data generating process for MOSAIC simulation experiments."""

from __future__ import annotations

import os

import numpy as np


def _env_int(name: str, default: int) -> int:
    val = os.environ.get(name)
    if val is None or val.strip() == "":
        return int(default)
    return int(val)


def _env_float(name: str, default: float) -> float:
    val = os.environ.get(name)
    if val is None or val.strip() == "":
        return float(default)
    return float(val)


def _r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    sse = float(np.mean((y_true - y_pred) ** 2))
    sst = float(np.mean((y_true - np.mean(y_true, axis=0, keepdims=True)) ** 2))
    if sst <= 1e-12:
        return 0.0
    return 1.0 - sse / sst


def _fit_rff_ridge_predict(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_pred: np.ndarray,
    *,
    seed: int,
    n_features: int,
    ridge_alpha: float,
    gamma: float | None,
) -> np.ndarray:
    """
    Fit a random Fourier feature ridge model on (X_train, y_train), then predict on X_pred.

    Used as an oracle approximation for τ^r(u,z) when analytic marginalization is intractable
    (e.g., nonlinear measurement with shared latent factors).
    """
    X_train = np.asarray(X_train, dtype=float)
    y_train = np.asarray(y_train, dtype=float).reshape(-1)
    X_pred = np.asarray(X_pred, dtype=float)

    if X_train.ndim != 2:
        raise ValueError("X_train must be 2D")
    if X_pred.ndim != 2:
        raise ValueError("X_pred must be 2D")
    if X_train.shape[0] != y_train.shape[0]:
        raise ValueError("Mismatched train shapes")

    rng = np.random.default_rng(seed)
    d_in = int(X_train.shape[1])
    if d_in == 0:
        return np.full(X_pred.shape[0], float(np.mean(y_train)), dtype=float)

    # Standardize inputs.
    mean = np.mean(X_train, axis=0, keepdims=True)
    std = np.std(X_train, axis=0, keepdims=True)
    std = np.where(std < 1e-8, 1.0, std)
    Xs = (X_train - mean) / std
    Xp = (X_pred - mean) / std

    gamma_f = float(gamma) if gamma is not None else 1.0 / max(d_in, 1)
    n_feat = int(max(10, n_features))

    # Random Fourier features for RBF kernel.
    W = rng.standard_normal((d_in, n_feat)) * np.sqrt(2.0 * gamma_f)
    b = rng.uniform(0.0, 2.0 * np.pi, size=(1, n_feat))

    # Use float32 for feature construction to reduce memory footprint.
    proj = (Xs.astype(np.float32) @ W.astype(np.float32)) + b.astype(np.float32)
    Phi = np.sqrt(2.0 / n_feat) * np.cos(proj)
    Phi = np.asarray(Phi, dtype=float)
    Phi = np.hstack([np.ones((Phi.shape[0], 1)), Phi])  # bias

    proj_p = (Xp.astype(np.float32) @ W.astype(np.float32)) + b.astype(np.float32)
    Phi_p = np.sqrt(2.0 / n_feat) * np.cos(proj_p)
    Phi_p = np.asarray(Phi_p, dtype=float)
    Phi_p = np.hstack([np.ones((Phi_p.shape[0], 1)), Phi_p])

    alpha = float(max(ridge_alpha, 1e-12))
    A = Phi.T @ Phi + alpha * np.eye(Phi.shape[1])
    rhs = Phi.T @ y_train
    w = np.linalg.solve(A, rhs)
    return Phi_p @ w


def _resolve_torch_device_str() -> str:
    device_str = os.environ.get("MOSAIC_DEVICE", "cpu").strip().lower()
    if device_str in ("", "auto"):
        return "cuda"  # resolved later if available
    return device_str


def _fit_torch_mlp_predict(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_pred: np.ndarray,
    *,
    seed: int,
) -> tuple[np.ndarray, float]:
    """
    Fit a small torch MLP regressor on (X_train, y_train) and predict on X_pred.

    Returns (y_pred, r2_in_sample).
    """
    try:
        import torch
        import torch.nn as nn
        from torch.utils.data import DataLoader, TensorDataset
    except Exception as e:  # pragma: no cover
        raise ImportError("PyTorch required for MLP oracle") from e

    X_train = np.asarray(X_train, dtype=np.float32)
    y_train = np.asarray(y_train, dtype=np.float32).reshape(-1, 1)
    X_pred = np.asarray(X_pred, dtype=np.float32)

    if X_train.ndim != 2 or X_pred.ndim != 2:
        raise ValueError("X must be 2D")
    if X_train.shape[0] != y_train.shape[0]:
        raise ValueError("Mismatched train shapes")

    device_str = _resolve_torch_device_str()
    if device_str == "cpu" or not torch.cuda.is_available():
        device = torch.device("cpu")
    elif device_str == "cuda":
        num_gpus = int(torch.cuda.device_count())
        if num_gpus <= 1:
            device = torch.device("cuda:0")
        else:
            device_idx = int(os.getpid()) % num_gpus
            device = torch.device(f"cuda:{device_idx}")
    else:
        device = torch.device(device_str)

    torch.manual_seed(int(seed))
    if device.type == "cuda":  # pragma: no cover
        torch.cuda.manual_seed_all(int(seed))

    # Standardize.
    mean = np.mean(X_train, axis=0, keepdims=True)
    std = np.std(X_train, axis=0, keepdims=True)
    std = np.where(std < 1e-6, 1.0, std)
    Xs = (X_train - mean) / std
    Xp = (X_pred - mean) / std

    # Train/val split.
    rng = np.random.default_rng(seed)
    n = int(Xs.shape[0])
    idx = rng.permutation(n)
    n_val = max(200, int(0.2 * n))
    val_idx = idx[:n_val]
    tr_idx = idx[n_val:]

    X_tr = torch.tensor(Xs[tr_idx], dtype=torch.float32)
    y_tr = torch.tensor(y_train[tr_idx], dtype=torch.float32)
    X_va = torch.tensor(Xs[val_idx], dtype=torch.float32)
    y_va = torch.tensor(y_train[val_idx], dtype=torch.float32)

    batch_size = _env_int("TAU_TRUE_MLP_BATCH_SIZE", 512)
    train_loader = DataLoader(
        TensorDataset(X_tr, y_tr),
        batch_size=min(batch_size, X_tr.shape[0]),
        shuffle=True,
        drop_last=False,
        pin_memory=(device.type == "cuda"),
    )

    hidden1 = _env_int("TAU_TRUE_MLP_HIDDEN1", 256)
    hidden2 = _env_int("TAU_TRUE_MLP_HIDDEN2", 128)
    dropout = _env_float("TAU_TRUE_MLP_DROPOUT", 0.0)

    model = nn.Sequential(
        nn.Linear(Xs.shape[1], hidden1),
        nn.ReLU(),
        nn.Dropout(dropout),
        nn.Linear(hidden1, hidden2),
        nn.ReLU(),
        nn.Dropout(dropout),
        nn.Linear(hidden2, 1),
    ).to(device)

    lr = _env_float("TAU_TRUE_MLP_LR", 1e-3)
    weight_decay = _env_float("TAU_TRUE_MLP_WEIGHT_DECAY", 1e-4)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.MSELoss()

    epochs = _env_int("TAU_TRUE_MLP_EPOCHS", 200)
    patience = _env_int("TAU_TRUE_MLP_PATIENCE", 20)

    best_val = float("inf")
    best_state = None
    bad = 0

    X_va_d = X_va.to(device, non_blocking=True)
    y_va_d = y_va.to(device, non_blocking=True)

    for _ in range(int(epochs)):
        model.train()
        for xb, yb in train_loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            optimizer.zero_grad()
            pred = model(xb)
            loss = loss_fn(pred, yb)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_loss = float(loss_fn(model(X_va_d), y_va_d).detach().cpu().numpy())

        if val_loss + 1e-6 < best_val:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    # Predict.
    model.eval()
    with torch.no_grad():
        Xp_t = torch.tensor(Xp, dtype=torch.float32, device=device)
        y_pred = model(Xp_t).detach().cpu().numpy().reshape(-1)

        # In-sample fit quality on MC sample.
        X_all = torch.tensor(Xs, dtype=torch.float32, device=device)
        y_all = model(X_all).detach().cpu().numpy().reshape(-1)

    r2_in = _r2_score(y_train.reshape(-1), y_all)
    if device.type == "cuda":  # pragma: no cover
        torch.cuda.empty_cache()
    return y_pred.astype(float), float(r2_in)


def generate_data(
    n_o: int,
    n_r: int,
    p_z: int,
    p_u: int,
    p_v: int,
    d_true: int,
    sigma_v_sq: float,
    sigma_u_sq: float = 0.5,
    outcome_type: str = "linear",
    measurement_type: str = "linear",
    measurement_scale: float = 1.0,
    shift_magnitude: float = 0.5,
    shift_type: str = "z_linear",
    shift_common: bool = False,
    os_confounding_u_strength: float = 0.0,
    os_confounding_u_dim: int = 10,
    latent_dim: int = 0,
    latent_scale_u: float = 0.0,
    latent_scale_v: float = 0.0,
    signal_weight_z: float = 1.0,
    signal_weight_v: float = 1.0,
    signal_weight_u: float = 1.0,
    signal_routing: str | None = None,
    baseline_strength: float = 1.0,
    tau_strength: float = 1.0,
    tau_freq: float = 1.0,
    tau_true_mode: str = "auto",
    tau_true_mc_samples: int = 20_000,
    tau_true_rff_features: int = 500,
    tau_true_ridge_alpha: float = 1e-3,
    tau_true_rff_gamma: float | None = None,
    seed: int | None = None,
):
    """Generate paired OS and RCT datasets with covariate mismatch."""
    rng = np.random.default_rng(seed)
    n = n_o + n_r

    rho = 0.5
    Sigma_ZZ = np.array([[rho ** abs(i - j) for j in range(p_z)] for i in range(p_z)])
    L_Z = np.linalg.cholesky(Sigma_ZZ)

    Z = rng.standard_normal((n, p_z)) @ L_Z.T

    Lambda_VZ = rng.standard_normal((p_v, p_z)) * 0.5 / np.sqrt(max(p_z, 1))
    Lambda_UZ = rng.standard_normal((p_u, p_z)) * 0.5 / np.sqrt(max(p_z, 1))

    measurement_type_l = str(measurement_type).strip().lower()
    measurement_scale_f = float(measurement_scale)

    latent_dim_i = int(max(0, latent_dim))
    latent_scale_u_f = float(latent_scale_u)
    latent_scale_v_f = float(latent_scale_v)

    if latent_dim_i > 0 and (latent_scale_u_f != 0.0 or latent_scale_v_f != 0.0):
        H_latent = rng.standard_normal((n, latent_dim_i))
        Lambda_VH = rng.standard_normal((p_v, latent_dim_i)) * 0.5 / np.sqrt(max(latent_dim_i, 1))
        Lambda_UH = rng.standard_normal((p_u, latent_dim_i)) * 0.5 / np.sqrt(max(latent_dim_i, 1))
    else:
        H_latent = None
        Lambda_VH = None
        Lambda_UH = None

    V_lin = Z @ Lambda_VZ.T
    U_lin = Z @ Lambda_UZ.T
    if H_latent is not None and Lambda_VH is not None and Lambda_UH is not None:
        if p_v > 0 and latent_scale_v_f != 0.0:
            V_lin = V_lin + latent_scale_v_f * (H_latent @ Lambda_VH.T)
        if p_u > 0 and latent_scale_u_f != 0.0:
            U_lin = U_lin + latent_scale_u_f * (H_latent @ Lambda_UH.T)

    if measurement_type_l in ("linear", "lin"):
        V_mean = V_lin
        U_mean = U_lin
    elif measurement_type_l in ("tanh", "nonlinear", "tanh_linear"):
        V_mean = np.tanh(measurement_scale_f * V_lin)
        U_mean = np.tanh(measurement_scale_f * U_lin)
    else:
        raise ValueError(f"Unsupported measurement_type: {measurement_type}")

    V = V_mean + np.sqrt(sigma_v_sq) * rng.standard_normal((n, p_v))
    U = U_mean + np.sqrt(sigma_u_sq) * rng.standard_normal((n, p_u))

    w_z = float(signal_weight_z)
    w_v = float(signal_weight_v)
    w_u = float(signal_weight_u)
    signal_routing_l = "manual" if signal_routing is None else str(signal_routing).strip().lower()
    if signal_routing_l in ("", "manual", "none"):
        signal_routing_l = "manual"
    elif signal_routing_l in ("v", "os", "os_only", "os-only"):
        private_strength = max(abs(w_v), abs(w_u), 1.0)
        w_v = private_strength
        w_u = 0.0
    elif signal_routing_l in ("u", "rct", "rct_only", "rct-only"):
        private_strength = max(abs(w_v), abs(w_u), 1.0)
        w_v = 0.0
        w_u = private_strength
    elif signal_routing_l in ("balanced", "both", "uv"):
        private_strength = max(abs(w_v), abs(w_u), 1.0) / np.sqrt(2.0)
        w_v = private_strength
        w_u = private_strength
    else:
        raise ValueError(f"Unsupported signal_routing: {signal_routing}")
    full_cov = np.hstack([w_z * Z, w_v * V, w_u * U])
    d_eff = min(d_true, p_z + p_v + p_u)
    P_true = rng.standard_normal((p_z + p_v + p_u, d_eff)) / np.sqrt(max(p_z + p_v + p_u, 1))
    H_true = full_cov @ P_true

    beta_1 = rng.standard_normal(d_eff)
    beta_0 = rng.standard_normal(d_eff)

    z_prop = Z[:, : min(10, p_z)]
    gamma = rng.standard_normal(z_prop.shape[1]) * 0.3
    gamma_u = None
    os_confounding_u_strength_f = float(os_confounding_u_strength)
    os_confounding_u_dim_i = int(max(0, os_confounding_u_dim))
    if os_confounding_u_strength_f != 0.0 and p_u > 0:
        k_u = min(p_u, os_confounding_u_dim_i)
        if k_u > 0:
            gamma_u = rng.standard_normal(k_u) * 0.3

    A = np.zeros(n, dtype=int)
    A[n_o:] = 2 * rng.binomial(1, 0.5, n_r) - 1

    logit = z_prop[:n_o] @ gamma
    if gamma_u is not None and p_u > 0:
        logit = logit + os_confounding_u_strength_f * (U[:n_o, : gamma_u.shape[0]] @ gamma_u)
    prob = 1.0 / (1.0 + np.exp(-logit))
    A[:n_o] = 2 * rng.binomial(1, prob) - 1

    outcome_type_l = str(outcome_type).strip().lower()
    if outcome_type_l == "linear":
        mu_1 = H_true @ beta_1
        mu_0 = H_true @ beta_0
    elif outcome_type_l == "quadratic":
        mu_1 = H_true @ beta_1 + 0.3 * np.sum(H_true**2, axis=1)
        mu_0 = H_true @ beta_0
    elif outcome_type_l == "sinusoidal":
        proj = H_true @ beta_1
        mu_1 = np.sin(proj) + 0.5 * proj
        mu_0 = H_true @ beta_0
    elif outcome_type_l == "baseline_sin_tau_linear":
        b_proj = H_true @ beta_0
        baseline = float(baseline_strength) * (np.sin(b_proj) + 0.5 * b_proj)
        tau_lin = float(tau_strength) * (H_true @ beta_1)
        mu_0 = baseline
        mu_1 = baseline + tau_lin
    elif outcome_type_l == "baseline_quad_tau_linear":
        baseline = float(baseline_strength) * (0.3 * np.sum(H_true**2, axis=1))
        tau_lin = float(tau_strength) * (H_true @ beta_1)
        mu_0 = baseline
        mu_1 = baseline + tau_lin
    elif outcome_type_l == "tau_sin":
        proj = H_true @ beta_1
        tau_nonlin = float(tau_strength) * np.sin(float(tau_freq) * proj)
        mu_0 = H_true @ beta_0
        mu_1 = mu_0 + tau_nonlin
    elif outcome_type_l == "tau_quad":
        proj = H_true @ beta_1
        tau_nonlin = float(tau_strength) * (proj**2)
        mu_0 = H_true @ beta_0
        mu_1 = mu_0 + tau_nonlin
    elif outcome_type_l == "tau_abs":
        proj = H_true @ beta_1
        tau_nonlin = float(tau_strength) * np.abs(proj)
        mu_0 = H_true @ beta_0
        mu_1 = mu_0 + tau_nonlin
    else:
        raise ValueError(f"Unsupported outcome_type: {outcome_type}")

    shift_type_l = str(shift_type).strip().lower()
    shift_dim_z = min(3, p_z)
    shift_dim_u = min(3, p_u)

    if shift_type_l in ("none", "no", "off"):
        w_shift_1 = np.zeros(0)
        w_shift_0 = np.zeros(0)
        delta_shift_1 = np.zeros(n, dtype=float)
        delta_shift_0 = np.zeros(n, dtype=float)
    else:
        if shift_type_l in ("z", "z_linear"):
            X_shift = Z[:, :shift_dim_z]
        elif shift_type_l in ("uz", "uz_linear", "u_z_linear"):
            X_shift = np.hstack([Z[:, :shift_dim_z], U[:, :shift_dim_u]])
        elif shift_type_l in ("uz_sin", "u_z_sin", "sin"):
            X_shift = np.hstack([Z[:, :shift_dim_z], U[:, :shift_dim_u]])
        else:
            raise ValueError(f"Unsupported shift_type: {shift_type}")

        if X_shift.shape[1] == 0:
            w_shift_1 = np.zeros(0)
            w_shift_0 = np.zeros(0)
            delta_shift_1 = np.zeros(n, dtype=float)
            delta_shift_0 = np.zeros(n, dtype=float)
        else:
            w_shift_1 = rng.standard_normal(X_shift.shape[1])
            if bool(shift_common):
                w_shift_0 = w_shift_1
            else:
                w_shift_0 = rng.standard_normal(X_shift.shape[1])

            lin1 = X_shift @ w_shift_1
            lin0 = X_shift @ w_shift_0
            if shift_type_l in ("uz_sin", "u_z_sin", "sin"):
                delta_shift_1 = float(shift_magnitude) * np.sin(lin1)
                delta_shift_0 = float(shift_magnitude) * np.sin(lin0)
            else:
                delta_shift_1 = float(shift_magnitude) * lin1
                delta_shift_0 = float(shift_magnitude) * lin0

    mu_1_obs = mu_1.copy()
    mu_0_obs = mu_0.copy()
    mu_1_obs[n_o:] += delta_shift_1[n_o:]
    mu_0_obs[n_o:] += delta_shift_0[n_o:]

    Y = np.where(A == 1, mu_1_obs, mu_0_obs) + rng.standard_normal(n)

    # Unit-level treatment effect depends on hidden V for RCT units.
    tau_true_unit = mu_1_obs[n_o:] - mu_0_obs[n_o:]

    # Target CATE in the paper is marginalized over V (structurally missing in the RCT):
    #   τ^r(u,z) = E[Y(1)-Y(-1) | U=u, Z=z, S=r]
    # Under the DGP, truth requires marginalizing over V | U,Z in general.
    Z_rct = Z[n_o:]
    U_rct = U[n_o:]

    # Auto-select truth mode.
    tau_true_mode_l = str(tau_true_mode).strip().lower()
    if tau_true_mode_l in ("", "auto"):
        if measurement_type_l in ("linear", "lin"):
            tau_true_mode_l = "analytic"
        elif H_latent is None or latent_scale_v_f == 0.0:
            # V mean is deterministic given Z, so V|Z is Gaussian even under tanh measurement.
            tau_true_mode_l = "analytic"
        else:
            tau_true_mode_l = "oracle"

    tau_true_marg_signal = None
    tau_true = None
    V_cond_mean_rct = None
    Sigma_V_cond = None

    if tau_true_mode_l == "analytic":
        # Analytic truth via Gaussian conditioning when possible.
        if measurement_type_l in ("linear", "lin"):
            V_mean_z = Z_rct @ Lambda_VZ.T
            U_mean_z = Z_rct @ Lambda_UZ.T
            if Lambda_VH is not None and Lambda_UH is not None and latent_scale_v_f != 0.0:
                Sigma_UU = (latent_scale_u_f**2) * (Lambda_UH @ Lambda_UH.T) + float(sigma_u_sq) * np.eye(p_u)
                Sigma_VV = (latent_scale_v_f**2) * (Lambda_VH @ Lambda_VH.T) + float(sigma_v_sq) * np.eye(p_v)
                Sigma_VU = (latent_scale_v_f * latent_scale_u_f) * (Lambda_VH @ Lambda_UH.T)
                Sigma_UU_inv = np.linalg.pinv(Sigma_UU)
                V_cond_mean_rct = V_mean_z + (U_rct - U_mean_z) @ Sigma_UU_inv.T @ Sigma_VU.T
                Sigma_V_cond = Sigma_VV - Sigma_VU @ Sigma_UU_inv @ Sigma_VU.T
            else:
                V_cond_mean_rct = V_mean_z
                Sigma_V_cond = float(sigma_v_sq) * np.eye(p_v)
        else:
            # V|Z is Gaussian with deterministic mean under tanh/no-latent settings.
            V_cond_mean_rct = np.tanh(measurement_scale_f * (Z_rct @ Lambda_VZ.T))
            Sigma_V_cond = float(sigma_v_sq) * np.eye(p_v)

        # Build E[H | U,Z] using the conditional mean of V.
        H_mean_rct = np.hstack([w_z * Z_rct, w_v * V_cond_mean_rct, w_u * U_rct]) @ P_true
        P_v = P_true[p_z : (p_z + p_v)]

        if outcome_type_l == "linear":
            mu1_marg = H_mean_rct @ beta_1
            mu0_marg = H_mean_rct @ beta_0
            tau_true_marg_signal = mu1_marg - mu0_marg
        elif outcome_type_l == "quadratic":
            base = H_mean_rct @ (beta_1 - beta_0)
            tr_cov = float(w_v**2) * float(np.trace(P_v.T @ Sigma_V_cond @ P_v))
            quad = 0.3 * (np.sum(H_mean_rct**2, axis=1) + tr_cov)
            tau_true_marg_signal = base + quad
        elif outcome_type_l == "sinusoidal":
            proj_mean = H_mean_rct @ beta_1
            pv_b1 = P_v @ beta_1
            var_proj = float(w_v**2) * float(pv_b1.T @ Sigma_V_cond @ pv_b1)
            sin_mean = np.sin(proj_mean) * np.exp(-0.5 * var_proj)
            mu0_marg = H_mean_rct @ beta_0
            tau_true_marg_signal = sin_mean + 0.5 * proj_mean - mu0_marg
        elif outcome_type_l in ("baseline_sin_tau_linear", "baseline_quad_tau_linear"):
            tau_true_marg_signal = float(tau_strength) * (H_mean_rct @ beta_1)
        elif outcome_type_l == "tau_sin":
            proj_mean = H_mean_rct @ beta_1
            pv_b1 = P_v @ beta_1
            var_proj = float(w_v**2) * float(pv_b1.T @ Sigma_V_cond @ pv_b1)
            tau_true_marg_signal = float(tau_strength) * np.sin(float(tau_freq) * proj_mean) * np.exp(
                -0.5 * (float(tau_freq) ** 2) * var_proj
            )
        elif outcome_type_l == "tau_quad":
            proj_mean = H_mean_rct @ beta_1
            pv_b1 = P_v @ beta_1
            var_proj = float(w_v**2) * float(pv_b1.T @ Sigma_V_cond @ pv_b1)
            tau_true_marg_signal = float(tau_strength) * (proj_mean**2 + var_proj)
        elif outcome_type_l == "tau_abs":
            from scipy.special import ndtr  # type: ignore

            proj_mean = H_mean_rct @ beta_1
            pv_b1 = P_v @ beta_1
            var_proj = float(w_v**2) * float(pv_b1.T @ Sigma_V_cond @ pv_b1)
            if var_proj <= 1e-12:
                tau_true_marg_signal = float(tau_strength) * np.abs(proj_mean)
            else:
                std_proj = float(np.sqrt(var_proj))
                # E[|X|] for X ~ N(mu, sigma^2) (folded normal).
                tau_true_marg_signal = float(tau_strength) * (
                    std_proj
                    * np.sqrt(2.0 / np.pi)
                    * np.exp(-0.5 * (proj_mean**2) / var_proj)
                    + proj_mean * (1.0 - 2.0 * ndtr(-proj_mean / std_proj))
                )
        else:  # pragma: no cover
            raise ValueError(f"Unsupported outcome_type for analytic truth: {outcome_type}")

        tau_true = tau_true_marg_signal + (delta_shift_1[n_o:] - delta_shift_0[n_o:])
    elif tau_true_mode_l == "oracle":
        # Approximate τ^r(u,z)=E[tau_unit|U,Z] by fitting a flexible regressor on a large
        # Monte Carlo RCT sample generated from the same DGP parameters.
        mc_n = _env_int("TAU_TRUE_MC_SAMPLES", int(tau_true_mc_samples))
        mc_n = int(max(2000, mc_n))
        oracle_model = os.environ.get("TAU_TRUE_ORACLE_MODEL", "mlp").strip().lower()
        rff_features = _env_int("TAU_TRUE_RFF_FEATURES", int(tau_true_rff_features))
        ridge_alpha = _env_float("TAU_TRUE_RIDGE_ALPHA", float(tau_true_ridge_alpha))
        gamma_rff = tau_true_rff_gamma

        # Monte Carlo covariates from the RCT covariate distribution.
        Z_mc = rng.standard_normal((mc_n, p_z)) @ L_Z.T

        if latent_dim_i > 0 and (latent_scale_u_f != 0.0 or latent_scale_v_f != 0.0):
            H_mc = rng.standard_normal((mc_n, latent_dim_i))
        else:
            H_mc = None

        V_lin_mc = Z_mc @ Lambda_VZ.T
        U_lin_mc = Z_mc @ Lambda_UZ.T
        if H_mc is not None and Lambda_VH is not None and Lambda_UH is not None:
            if p_v > 0 and latent_scale_v_f != 0.0:
                V_lin_mc = V_lin_mc + latent_scale_v_f * (H_mc @ Lambda_VH.T)
            if p_u > 0 and latent_scale_u_f != 0.0:
                U_lin_mc = U_lin_mc + latent_scale_u_f * (H_mc @ Lambda_UH.T)

        if measurement_type_l in ("linear", "lin"):
            V_mean_mc = V_lin_mc
            U_mean_mc = U_lin_mc
        elif measurement_type_l in ("tanh", "nonlinear", "tanh_linear"):
            V_mean_mc = np.tanh(measurement_scale_f * V_lin_mc)
            U_mean_mc = np.tanh(measurement_scale_f * U_lin_mc)
        else:  # pragma: no cover
            raise ValueError(f"Unsupported measurement_type: {measurement_type}")

        V_mc = V_mean_mc + np.sqrt(sigma_v_sq) * rng.standard_normal((mc_n, p_v))
        U_mc = U_mean_mc + np.sqrt(sigma_u_sq) * rng.standard_normal((mc_n, p_u))

        full_cov_mc = np.hstack([w_z * Z_mc, w_v * V_mc, w_u * U_mc])
        H_true_mc = full_cov_mc @ P_true

        if outcome_type_l == "linear":
            mu1_mc = H_true_mc @ beta_1
            mu0_mc = H_true_mc @ beta_0
        elif outcome_type_l == "quadratic":
            mu1_mc = H_true_mc @ beta_1 + 0.3 * np.sum(H_true_mc**2, axis=1)
            mu0_mc = H_true_mc @ beta_0
        elif outcome_type_l == "sinusoidal":
            proj_mc = H_true_mc @ beta_1
            mu1_mc = np.sin(proj_mc) + 0.5 * proj_mc
            mu0_mc = H_true_mc @ beta_0
        elif outcome_type_l == "baseline_sin_tau_linear":
            b_proj_mc = H_true_mc @ beta_0
            baseline_mc = float(baseline_strength) * (np.sin(b_proj_mc) + 0.5 * b_proj_mc)
            tau_lin_mc = float(tau_strength) * (H_true_mc @ beta_1)
            mu0_mc = baseline_mc
            mu1_mc = baseline_mc + tau_lin_mc
        elif outcome_type_l == "baseline_quad_tau_linear":
            baseline_mc = float(baseline_strength) * (0.3 * np.sum(H_true_mc**2, axis=1))
            tau_lin_mc = float(tau_strength) * (H_true_mc @ beta_1)
            mu0_mc = baseline_mc
            mu1_mc = baseline_mc + tau_lin_mc
        elif outcome_type_l == "tau_sin":
            proj_mc = H_true_mc @ beta_1
            tau_nonlin_mc = float(tau_strength) * np.sin(float(tau_freq) * proj_mc)
            mu0_mc = H_true_mc @ beta_0
            mu1_mc = mu0_mc + tau_nonlin_mc
        elif outcome_type_l == "tau_quad":
            proj_mc = H_true_mc @ beta_1
            tau_nonlin_mc = float(tau_strength) * (proj_mc**2)
            mu0_mc = H_true_mc @ beta_0
            mu1_mc = mu0_mc + tau_nonlin_mc
        elif outcome_type_l == "tau_abs":
            proj_mc = H_true_mc @ beta_1
            tau_nonlin_mc = float(tau_strength) * np.abs(proj_mc)
            mu0_mc = H_true_mc @ beta_0
            mu1_mc = mu0_mc + tau_nonlin_mc
        else:  # pragma: no cover
            raise ValueError(f"Unsupported outcome_type: {outcome_type}")

        # Apply RCT shift on the MC sample using the same shift coefficients.
        if shift_type_l in ("none", "no", "off") or shift_magnitude == 0.0:
            d1_mc = np.zeros(mc_n, dtype=float)
            d0_mc = np.zeros(mc_n, dtype=float)
        else:
            if shift_type_l in ("z", "z_linear"):
                X_shift_mc = Z_mc[:, :shift_dim_z]
            elif shift_type_l in ("uz", "uz_linear", "u_z_linear", "uz_sin", "u_z_sin", "sin"):
                X_shift_mc = np.hstack([Z_mc[:, :shift_dim_z], U_mc[:, :shift_dim_u]])
            else:  # pragma: no cover
                raise ValueError(f"Unsupported shift_type: {shift_type}")

            if X_shift_mc.shape[1] == 0:
                d1_mc = np.zeros(mc_n, dtype=float)
                d0_mc = np.zeros(mc_n, dtype=float)
            else:
                lin1_mc = X_shift_mc @ w_shift_1
                lin0_mc = X_shift_mc @ w_shift_0
                if shift_type_l in ("uz_sin", "u_z_sin", "sin"):
                    d1_mc = float(shift_magnitude) * np.sin(lin1_mc)
                    d0_mc = float(shift_magnitude) * np.sin(lin0_mc)
                else:
                    d1_mc = float(shift_magnitude) * lin1_mc
                    d0_mc = float(shift_magnitude) * lin0_mc

        tau_unit_mc = (mu1_mc + d1_mc) - (mu0_mc + d0_mc)

        X_train = np.hstack([U_mc, Z_mc])
        X_eval = np.hstack([U_rct, Z_rct])
        oracle_seed = int(seed or 0) + 123

        if oracle_model in ("mlp", "torch", "nn"):
            try:
                tau_pred, meta_oracle_r2 = _fit_torch_mlp_predict(X_train, tau_unit_mc, X_eval, seed=oracle_seed)
            except Exception:
                tau_pred = _fit_rff_ridge_predict(
                    X_train,
                    tau_unit_mc,
                    X_eval,
                    seed=oracle_seed,
                    n_features=rff_features,
                    ridge_alpha=ridge_alpha,
                    gamma=gamma_rff,
                )
                tau_fit = _fit_rff_ridge_predict(
                    X_train,
                    tau_unit_mc,
                    X_train,
                    seed=oracle_seed,
                    n_features=rff_features,
                    ridge_alpha=ridge_alpha,
                    gamma=gamma_rff,
                )
                meta_oracle_r2 = _r2_score(tau_unit_mc, tau_fit)
        else:
            tau_pred = _fit_rff_ridge_predict(
                X_train,
                tau_unit_mc,
                X_eval,
                seed=oracle_seed,
                n_features=rff_features,
                ridge_alpha=ridge_alpha,
                gamma=gamma_rff,
            )
            tau_fit = _fit_rff_ridge_predict(
                X_train,
                tau_unit_mc,
                X_train,
                seed=oracle_seed,
                n_features=rff_features,
                ridge_alpha=ridge_alpha,
                gamma=gamma_rff,
            )
            meta_oracle_r2 = _r2_score(tau_unit_mc, tau_fit)

        tau_true_marg_signal = tau_pred - (delta_shift_1[n_o:] - delta_shift_0[n_o:])
        tau_true = tau_pred
    else:
        raise ValueError(f"Unsupported tau_true_mode: {tau_true_mode}")

    os_data = {
        "Z": Z[:n_o],
        "V": V[:n_o],
        "A": A[:n_o],
        "Y": Y[:n_o],
    }
    rct_data = {
        "U": U[n_o:],
        "Z": Z[n_o:],
        "A": A[n_o:],
        "Y": Y[n_o:],
        "V_hidden": V[n_o:],
    }

    meta = {
        "P_true": P_true,
        "beta_1": beta_1,
        "beta_0": beta_0,
        "Lambda_VZ": Lambda_VZ,
        "Lambda_UZ": Lambda_UZ,
        "Lambda_VH": Lambda_VH,
        "Lambda_UH": Lambda_UH,
        "latent_dim": latent_dim_i,
        "latent_scale_u": latent_scale_u_f,
        "latent_scale_v": latent_scale_v_f,
        "signal_weight_z": w_z,
        "signal_weight_v": w_v,
        "signal_weight_u": w_u,
        "signal_routing": signal_routing_l,
        "measurement_type": measurement_type,
        "measurement_scale": measurement_scale_f,
        "shift_type": shift_type_l,
        "shift_common": bool(shift_common),
        "w_shift_1": w_shift_1,
        "w_shift_0": w_shift_0,
        "os_confounding_u_strength": os_confounding_u_strength_f,
        "os_confounding_u_dim": os_confounding_u_dim_i,
        "gamma_z": gamma,
        "gamma_u": gamma_u,
        "delta_shift_1": delta_shift_1,
        "delta_shift_0": delta_shift_0,
        "tau_true_unit": tau_true_unit,
        "tau_true_marg_signal": tau_true_marg_signal,
        "tau_true_mode": tau_true_mode_l,
        "oracle_tau_r2": float(meta_oracle_r2) if tau_true_mode_l == "oracle" else np.nan,
        "V_cond_mean_rct": V_cond_mean_rct,
        "Sigma_V_cond": Sigma_V_cond,
    }

    return os_data, rct_data, tau_true, meta
