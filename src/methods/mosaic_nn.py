"""MOSAIC-NN: neural embedding transfer with alignment + calibration."""

from __future__ import annotations

import os

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from ..calibration import calibrate_and_blend
from ..diagnostics import diagnostics_enabled, write_jsonl
from ..utils import (
    concat_uz,
    doubly_robust_pseudo,
    fit_regressor,
    make_folds,
)

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset

    HAS_TORCH = True
except ImportError:  # pragma: no cover
    HAS_TORCH = False


def _env_str(name: str, default: str) -> str:
    val = os.environ.get(name)
    if val is None or val.strip() == "":
        return str(default)
    return str(val)


def _get_device(*, random_state: int) -> "torch.device":
    """
    Resolve torch device for MOSAIC-NN.

    Controlled via env var:
      - `MOSAIC_DEVICE=cpu|cuda|cuda:0|cuda:1|auto` (default: cpu)

    If `MOSAIC_DEVICE=cuda` (no index) and multiple GPUs are available, the
    device is chosen deterministically per process via `pid % num_gpus`, which
    plays well with `ProcessPoolExecutor`.
    """
    if not HAS_TORCH:  # pragma: no cover
        raise ImportError("PyTorch required for MOSAIC-NN")

    device_str = os.environ.get("MOSAIC_DEVICE", "cpu").strip().lower()
    if device_str in ("", "auto"):
        device_str = "cuda" if torch.cuda.is_available() else "cpu"

    if device_str == "cpu" or not torch.cuda.is_available():
        return torch.device("cpu")

    if device_str == "cuda":
        num_gpus = int(torch.cuda.device_count())
        if num_gpus <= 1:
            return torch.device("cuda:0")
        device_idx = int(os.getpid()) % num_gpus
        return torch.device(f"cuda:{device_idx}")

    return torch.device(device_str)


class _ResBlock(nn.Module):
    def __init__(self, dim: int, *, dropout: float = 0.0):
        super().__init__()
        self.fc1 = nn.Linear(dim, dim)
        self.fc2 = nn.Linear(dim, dim)
        self.act = nn.ReLU()
        self.norm = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        h = self.fc1(x)
        h = self.act(h)
        h = self.dropout(h)
        h = self.fc2(h)
        return self.norm(x + h)


def _build_encoder(input_dim, embed_dim, hidden_dims=(64, 32)):
    encoder_type = _env_str("MOSAIC_NN_ENCODER", "resmlp_ln").strip().lower()

    if encoder_type in ("mlp", "mlp_bn", "batchnorm"):
        layers = []
        prev = input_dim
        for h in hidden_dims:
            layers += [nn.Linear(prev, h), nn.ReLU(), nn.BatchNorm1d(h)]
            prev = h
        layers.append(nn.Linear(prev, embed_dim))
        return nn.Sequential(*layers)

    # Default: residual MLP + LayerNorm (more stable under shift than BatchNorm).
    hidden_dim = int(hidden_dims[0]) if len(hidden_dims) > 0 else 64
    n_blocks = max(2, len(hidden_dims))
    dropout = float(os.environ.get("MOSAIC_NN_DROPOUT", "0.0"))

    layers = [nn.Linear(input_dim, hidden_dim), nn.ReLU(), nn.LayerNorm(hidden_dim)]
    for _ in range(n_blocks):
        layers.append(_ResBlock(hidden_dim, dropout=dropout))
        layers.append(nn.ReLU())
    layers.append(nn.Linear(hidden_dim, embed_dim))
    return nn.Sequential(*layers)


def _build_head(input_dim: int) -> "nn.Module":
    head_type = _env_str("MOSAIC_NN_HEAD", "linear").strip().lower()
    if head_type in ("linear", "lin"):
        return nn.Linear(input_dim, 1)
    if head_type in ("mlp", "mlp1"):
        hidden = int(os.environ.get("MOSAIC_NN_HEAD_HIDDEN", "32"))
        return nn.Sequential(nn.Linear(input_dim, hidden), nn.ReLU(), nn.Linear(hidden, 1))
    raise ValueError(f"Unknown MOSAIC_NN_HEAD: {head_type}")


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


class _TwoTowerEncoder(nn.Module):
    def __init__(self, z_net: "nn.Module", priv_net: "nn.Module", out_net: "nn.Module"):
        super().__init__()
        self.z_net = z_net
        self.priv_net = priv_net
        self.out_net = out_net

    def forward(self, z, priv):
        z_h = self.z_net(z)
        p_h = self.priv_net(priv)
        h_in = torch.cat([z_h, p_h], dim=-1)
        return self.out_net(h_in)


def _build_tower_net(input_dim: int, hidden_dim: int) -> "nn.Module":
    dropout = float(os.environ.get("MOSAIC_NN_DROPOUT", "0.0"))
    n_blocks = _env_int("MOSAIC_NN_TW_BLOCKS", 2)
    layers = [nn.Linear(input_dim, hidden_dim), nn.ReLU(), nn.LayerNorm(hidden_dim)]
    for _ in range(max(0, n_blocks)):
        layers.append(_ResBlock(hidden_dim, dropout=dropout))
        layers.append(nn.ReLU())
    return nn.Sequential(*layers)


def _fit_cate_mlp(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    *,
    device: "torch.device",
    seed: int,
) -> np.ndarray:
    torch.manual_seed(int(seed))
    if device.type == "cuda":  # pragma: no cover
        torch.cuda.manual_seed_all(int(seed))

    X_tr = np.asarray(X_tr, dtype=float)
    y_tr = np.asarray(y_tr, dtype=float).reshape(-1)
    X_va = np.asarray(X_va, dtype=float)

    scaler = StandardScaler().fit(X_tr)
    X_tr_s = scaler.transform(X_tr).astype(np.float32)
    X_va_s = scaler.transform(X_va).astype(np.float32)
    y_tr_f = y_tr.astype(np.float32)

    # Train/val split.
    rng = np.random.default_rng(seed)
    idx = rng.permutation(X_tr_s.shape[0])
    val_frac = float(os.environ.get("MOSAIC_NN_CATE_VAL_FRAC", "0.2"))
    n_val = max(50, int(val_frac * X_tr_s.shape[0]))
    n_val = min(n_val, max(10, X_tr_s.shape[0] - 10))
    va_idx = idx[:n_val]
    tr_idx = idx[n_val:]

    X_train_t = torch.tensor(X_tr_s[tr_idx], dtype=torch.float32)
    y_train_t = torch.tensor(y_tr_f[tr_idx], dtype=torch.float32)
    X_val_t = torch.tensor(X_tr_s[va_idx], dtype=torch.float32)
    y_val_t = torch.tensor(y_tr_f[va_idx], dtype=torch.float32)

    batch_size = _env_int("MOSAIC_NN_CATE_BATCH_SIZE", 256)
    loader = DataLoader(
        TensorDataset(X_train_t, y_train_t),
        batch_size=min(batch_size, X_train_t.shape[0]),
        shuffle=True,
        drop_last=False,
        pin_memory=(device.type == "cuda"),
    )

    hidden = _env_int("MOSAIC_NN_CATE_HIDDEN", 128)
    hidden2 = _env_int("MOSAIC_NN_CATE_HIDDEN2", 64)
    dropout = float(os.environ.get("MOSAIC_NN_CATE_DROPOUT", "0.0"))

    model = nn.Sequential(
        nn.Linear(X_tr_s.shape[1], hidden),
        nn.ReLU(),
        nn.Dropout(dropout),
        nn.Linear(hidden, hidden2),
        nn.ReLU(),
        nn.Dropout(dropout),
        nn.Linear(hidden2, 1),
    ).to(device)

    lr = _env_float("MOSAIC_NN_CATE_LR", 1e-3)
    weight_decay = _env_float("MOSAIC_NN_CATE_WEIGHT_DECAY", 1e-4)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.MSELoss()

    epochs = _env_int("MOSAIC_NN_CATE_EPOCHS", 200)
    patience = _env_int("MOSAIC_NN_CATE_PATIENCE", 20)
    best_val = float("inf")
    best_state = None
    bad = 0

    X_val_d = X_val_t.to(device, non_blocking=True)
    y_val_d = y_val_t.to(device, non_blocking=True).reshape(-1, 1)

    for _ in range(int(epochs)):
        model.train()
        for xb, yb in loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True).reshape(-1, 1)
            optimizer.zero_grad()
            pred = model(xb)
            loss = loss_fn(pred, yb)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_loss = float(loss_fn(model(X_val_d), y_val_d).detach().cpu().numpy())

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

    model.eval()
    with torch.no_grad():
        X_va_t = torch.tensor(X_va_s, dtype=torch.float32, device=device)
        out = model(X_va_t).squeeze(-1).detach().cpu().numpy()
    return np.asarray(out, dtype=float)


def _build_combiner(input_dim: int, hidden_dim: int, embed_dim: int) -> "nn.Module":
    dropout = float(os.environ.get("MOSAIC_NN_DROPOUT", "0.0"))
    n_blocks = _env_int("MOSAIC_NN_TW_BLOCKS", 2)
    layers = [nn.Linear(input_dim, hidden_dim), nn.ReLU(), nn.LayerNorm(hidden_dim)]
    for _ in range(max(0, n_blocks)):
        layers.append(_ResBlock(hidden_dim, dropout=dropout))
        layers.append(nn.ReLU())
    layers.append(nn.Linear(hidden_dim, embed_dim))
    return nn.Sequential(*layers)


def _embedding_bound_terms_np(H_rct: np.ndarray, H_os: np.ndarray, Z_rct: np.ndarray, Z_os: np.ndarray) -> dict[str, float]:
    """Observable additive terms in Lemma 1's conditional-mean proxy bound."""
    z_scaler = StandardScaler().fit(np.asarray(Z_os, dtype=float))
    Z_os_s = z_scaler.transform(np.asarray(Z_os, dtype=float))
    Z_rct_s = z_scaler.transform(np.asarray(Z_rct, dtype=float))
    H_rct = np.asarray(H_rct, dtype=float)
    H_os = np.asarray(H_os, dtype=float)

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


def _train_stage1(
    Z_os,
    V_os,
    A_os,
    Y_os,
    embed_dim,
    device,
    *,
    lr=1e-3,
    epochs=100,
    batch_size=256,
    max_os_samples=8000,
    seed=0,
):
    """Stage 1: train OS encoder + outcome heads jointly."""
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    X_zv = np.hstack([Z_os, V_os])
    if X_zv.shape[0] > max_os_samples:
        rng = np.random.default_rng(seed)
        idx = rng.choice(X_zv.shape[0], size=max_os_samples, replace=False)
        X_zv = X_zv[idx]
        A_os = A_os[idx]
        Y_os = Y_os[idx]
    scaler = StandardScaler().fit(X_zv)
    X_scaled = scaler.transform(X_zv)

    X_t = torch.tensor(X_scaled, dtype=torch.float32)
    A_t = torch.tensor(A_os, dtype=torch.float32)
    Y_t = torch.tensor(Y_os, dtype=torch.float32)

    phi_o = _build_encoder(X_scaled.shape[1], embed_dim).to(device)
    head_1 = _build_head(embed_dim).to(device)
    head_0 = _build_head(embed_dim).to(device)

    params = list(phi_o.parameters()) + list(head_1.parameters()) + list(head_0.parameters())
    optimizer = torch.optim.Adam(params, lr=lr, weight_decay=1e-4)

    bs = min(batch_size, X_t.shape[0])
    if bs < 2:
        bs = X_t.shape[0]
    loader = DataLoader(
        TensorDataset(X_t, A_t, Y_t),
        batch_size=bs,
        shuffle=True,
        drop_last=(bs >= 2),
        pin_memory=(device.type == "cuda"),
    )

    phi_o.train()
    head_1.train()
    head_0.train()

    for _ in range(epochs):
        for X_b, A_b, Y_b in loader:
            X_b = X_b.to(device, non_blocking=True)
            A_b = A_b.to(device, non_blocking=True)
            Y_b = Y_b.to(device, non_blocking=True)
            h = phi_o(X_b)
            mu1 = head_1(h).squeeze(-1)
            mu0 = head_0(h).squeeze(-1)
            pred = torch.where(A_b == 1, mu1, mu0)
            loss = nn.functional.mse_loss(pred, Y_b)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    phi_o.eval()
    head_1.eval()
    head_0.eval()
    return phi_o, head_1, head_0, scaler


def _train_stage1_two_tower(
    Z_os,
    V_os,
    A_os,
    Y_os,
    embed_dim: int,
    device,
    *,
    lr=1e-3,
    epochs=100,
    batch_size=256,
    max_os_samples=8000,
    seed=0,
):
    """Stage 1 (two-tower): train shared-Z encoder + V encoder + outcome heads on OS."""
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    Z_os = np.asarray(Z_os, dtype=float)
    V_os = np.asarray(V_os, dtype=float)
    A_os = np.asarray(A_os, dtype=int)
    Y_os = np.asarray(Y_os, dtype=float)

    if Z_os.shape[0] > max_os_samples:
        rng = np.random.default_rng(seed)
        idx = rng.choice(Z_os.shape[0], size=max_os_samples, replace=False)
        Z_os = Z_os[idx]
        V_os = V_os[idx]
        A_os = A_os[idx]
        Y_os = Y_os[idx]

    z_scaler = StandardScaler().fit(Z_os)
    v_scaler = StandardScaler().fit(V_os)
    Z_scaled = z_scaler.transform(Z_os)
    V_scaled = v_scaler.transform(V_os)

    Z_t = torch.tensor(Z_scaled, dtype=torch.float32)
    V_t = torch.tensor(V_scaled, dtype=torch.float32)
    A_t = torch.tensor(A_os, dtype=torch.float32)
    Y_t = torch.tensor(Y_os, dtype=torch.float32)

    hidden_z = _env_int("MOSAIC_NN_TW_HIDDEN_Z", 64)
    hidden_priv = _env_int("MOSAIC_NN_TW_HIDDEN_PRIV", 64)
    hidden_out = _env_int("MOSAIC_NN_TW_HIDDEN_OUT", 64)

    z_net = _build_tower_net(int(Z_scaled.shape[1]), hidden_z)
    v_net = _build_tower_net(int(V_scaled.shape[1]), hidden_priv)
    out_net = _build_combiner(hidden_z + hidden_priv, hidden_out, int(embed_dim))
    encoder_o = _TwoTowerEncoder(z_net, v_net, out_net).to(device)

    head_1 = _build_head(int(embed_dim)).to(device)
    head_0 = _build_head(int(embed_dim)).to(device)

    params = list(encoder_o.parameters()) + list(head_1.parameters()) + list(head_0.parameters())
    optimizer = torch.optim.Adam(params, lr=lr, weight_decay=1e-4)

    bs = min(int(batch_size), int(Z_t.shape[0]))
    if bs < 2:
        bs = int(Z_t.shape[0])
    loader = DataLoader(
        TensorDataset(Z_t, V_t, A_t, Y_t),
        batch_size=bs,
        shuffle=True,
        drop_last=(bs >= 2),
        pin_memory=(device.type == "cuda"),
    )

    encoder_o.train()
    head_1.train()
    head_0.train()

    for _ in range(int(epochs)):
        for Z_b, V_b, A_b, Y_b in loader:
            Z_b = Z_b.to(device, non_blocking=True)
            V_b = V_b.to(device, non_blocking=True)
            A_b = A_b.to(device, non_blocking=True)
            Y_b = Y_b.to(device, non_blocking=True)

            h = encoder_o(Z_b, V_b)
            mu1 = head_1(h).squeeze(-1)
            mu0 = head_0(h).squeeze(-1)
            pred = torch.where(A_b == 1, mu1, mu0)
            loss = nn.functional.mse_loss(pred, Y_b)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    encoder_o.eval()
    head_1.eval()
    head_0.eval()
    return encoder_o, head_1, head_0, z_scaler, v_scaler


def _rbf_mmd_torch(X, Y, sigma=None):
    """Differentiable MMD with RBF kernel."""
    if sigma is None:
        with torch.no_grad():
            XY = torch.cat([X, Y], dim=0)
            dists = torch.cdist(XY, XY) ** 2
            pos = dists[dists > 0]
            if pos.numel() == 0:
                sigma = torch.tensor(1.0, device=X.device, dtype=X.dtype)
            else:
                sigma = torch.sqrt(torch.median(pos) + 1e-6)
    gamma = 1.0 / (2.0 * sigma**2 + 1e-8)
    Kxx = torch.exp(-gamma * torch.cdist(X, X) ** 2)
    Kyy = torch.exp(-gamma * torch.cdist(Y, Y) ** 2)
    Kxy = torch.exp(-gamma * torch.cdist(X, Y) ** 2)
    return Kxx.mean() + Kyy.mean() - 2.0 * Kxy.mean()


def _train_stage2(
    head_1,
    head_0,
    H_os_t,
    X_rct,
    A_rct,
    Y_rct,
    embed_dim,
    device,
    *,
    lambda_align=2.0,
    lr=1e-3,
    epochs=60,
    batch_size=128,
    seed=0,
    align_mode: str = "cond_mean",
    align_ref=None,
):
    """Stage 2: train RCT encoder with calibration + alignment."""
    torch.manual_seed(seed + 42)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed + 42)

    # Freeze the transferred OS heads, but keep gradients flowing through them
    # to the RCT encoder (phi_r). This is critical: using `torch.no_grad()` on
    # head outputs blocks calibration gradients from shaping `phi_r`.
    for p in head_1.parameters():
        p.requires_grad_(False)
    for p in head_0.parameters():
        p.requires_grad_(False)
    head_1.eval()
    head_0.eval()

    scaler_rct = StandardScaler().fit(X_rct)
    X_rct_scaled = scaler_rct.transform(X_rct)

    X_rct_t = torch.tensor(X_rct_scaled, dtype=torch.float32, device=device)
    A_rct_t = torch.tensor(A_rct, dtype=torch.float32, device=device)
    Y_rct_t = torch.tensor(Y_rct, dtype=torch.float32, device=device)

    phi_r = _build_encoder(X_rct_scaled.shape[1], embed_dim).to(device)
    delta_1 = nn.Linear(embed_dim, 1).to(device)
    delta_0 = nn.Linear(embed_dim, 1).to(device)

    params = list(phi_r.parameters()) + list(delta_1.parameters()) + list(delta_0.parameters())
    optimizer = torch.optim.Adam(params, lr=lr, weight_decay=1e-4)

    n_rct = X_rct_t.shape[0]
    n_os_align = min(H_os_t.shape[0], 500)
    align_mode = str(align_mode).strip().lower()

    H_target_t = None
    if align_mode in ("cond_mean", "conditional_mean", "z_cond_mean"):
        if align_ref is None:
            raise ValueError("align_ref required for cond_mean alignment")
        z_scaler, z_to_h, p_z = align_ref
        Z_rct = np.asarray(X_rct[:, -int(p_z) :], dtype=float)
        H_target = z_to_h.predict(z_scaler.transform(Z_rct))
        H_target_t = torch.tensor(H_target, dtype=torch.float32, device=device)
    elif align_mode in ("impute_zv", "zv_impute", "phi_o_impute"):
        if align_ref is None:
            raise ValueError("align_ref required for impute_zv alignment")
        if isinstance(align_ref, np.ndarray):
            H_target_t = torch.tensor(align_ref, dtype=torch.float32, device=device)
        else:
            H_target_t = align_ref
    elif align_mode in ("mmd", "rbf_mmd"):
        pass
    else:
        raise ValueError(f"Unknown align_mode: {align_mode}")

    phi_r.train()
    delta_1.train()
    delta_0.train()

    for epoch_idx in range(epochs):
        perm = torch.randperm(n_rct)
        for start in range(0, n_rct, batch_size):
            idx = perm[start : start + batch_size]
            if idx.numel() < 2:
                continue

            X_b = X_rct_t[idx]
            A_b = A_rct_t[idx]
            Y_b = Y_rct_t[idx]

            h_r = phi_r(X_b)

            mu1_os = head_1(h_r).squeeze(-1)
            mu0_os = head_0(h_r).squeeze(-1)

            d1 = delta_1(h_r).squeeze(-1)
            d0 = delta_0(h_r).squeeze(-1)

            mu1_cal = mu1_os + d1
            mu0_cal = mu0_os + d0
            pred = torch.where(A_b == 1, mu1_cal, mu0_cal)
            cal_loss = nn.functional.mse_loss(pred, Y_b)

            if H_target_t is not None:
                align_loss = nn.functional.mse_loss(h_r, H_target_t[idx])
            else:
                os_idx = torch.randperm(H_os_t.shape[0])[: min(idx.numel(), n_os_align)]
                h_os_batch = H_os_t[os_idx]
                # RBF-MMD alignment (full distributional matching).
                align_loss = _rbf_mmd_torch(h_r, h_os_batch)

            # Anneal lambda: full value for first 60% of epochs, then
            # linearly decay to lambda/5 so calibration dominates late updates.
            progress = epoch_idx / max(epochs - 1, 1)
            if progress < 0.6:
                lam = lambda_align
            else:
                decay_progress = (progress - 0.6) / 0.4
                lam = lambda_align * (1.0 - 0.8 * decay_progress)
            loss = cal_loss + lam * align_loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    phi_r.eval()
    delta_1.eval()
    delta_0.eval()
    return phi_r, delta_1, delta_0, scaler_rct


def _train_stage2_two_tower(
    encoder_o: _TwoTowerEncoder,
    head_1,
    head_0,
    H_os_t,
    U_rct,
    Z_rct,
    A_rct,
    Y_rct,
    embed_dim: int,
    device,
    z_scaler: StandardScaler,
    *,
    lambda_align: float = 0.0,
    lr: float = 1e-3,
    epochs: int = 60,
    batch_size: int = 128,
    seed: int = 0,
    align_mode: str = "none",
    align_ref=None,
):
    """Stage 2 (two-tower): learn a U-tower that plugs into the frozen shared-Z + combiner."""
    torch.manual_seed(seed + 42)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed + 42)

    align_mode = str(align_mode).strip().lower()

    # Freeze transferred heads.
    for p in head_1.parameters():
        p.requires_grad_(False)
    for p in head_0.parameters():
        p.requires_grad_(False)
    head_1.eval()
    head_0.eval()

    # Reuse (and freeze by default) the shared Z tower + combiner from Stage 1.
    z_net = encoder_o.z_net
    out_net = encoder_o.out_net
    finetune_shared = _env_str("MOSAIC_NN_TW_FINETUNE_SHARED", "0").strip().lower() in ("1", "true", "yes")
    if not finetune_shared:
        for p in z_net.parameters():
            p.requires_grad_(False)
        for p in out_net.parameters():
            p.requires_grad_(False)
        z_net.eval()
        out_net.eval()
    else:
        z_net.train()
        out_net.train()

    U_rct = np.asarray(U_rct, dtype=float)
    Z_rct = np.asarray(Z_rct, dtype=float)
    A_rct = np.asarray(A_rct, dtype=int)
    Y_rct = np.asarray(Y_rct, dtype=float)

    # Scale Z using the OS scaler (shared anchor) and U using a fold-specific scaler.
    Z_scaled = z_scaler.transform(Z_rct)
    u_scaler = StandardScaler().fit(U_rct)
    U_scaled = u_scaler.transform(U_rct)

    Z_t = torch.tensor(Z_scaled, dtype=torch.float32, device=device)
    U_t = torch.tensor(U_scaled, dtype=torch.float32, device=device)
    A_t = torch.tensor(A_rct, dtype=torch.float32, device=device)
    Y_t = torch.tensor(Y_rct, dtype=torch.float32, device=device)

    hidden_priv = _env_int("MOSAIC_NN_TW_HIDDEN_PRIV", 64)
    u_net = _build_tower_net(int(U_scaled.shape[1]), hidden_priv).to(device)
    delta_1 = nn.Linear(int(embed_dim), 1).to(device)
    delta_0 = nn.Linear(int(embed_dim), 1).to(device)

    params = list(u_net.parameters()) + list(delta_1.parameters()) + list(delta_0.parameters())
    if finetune_shared:
        params += list(z_net.parameters()) + list(out_net.parameters())
    optimizer = torch.optim.Adam(params, lr=lr, weight_decay=1e-4)

    n = int(Z_t.shape[0])
    n_os_align = min(int(H_os_t.shape[0]), 500)

    H_target_t = None
    if align_mode in ("none", "off", "0", ""):
        H_target_t = None
    elif align_mode in ("cond_mean", "conditional_mean", "z_cond_mean"):
        if align_ref is None:
            raise ValueError("align_ref required for cond_mean alignment")
        z_to_h = align_ref
        H_target = z_to_h.predict(z_scaler.transform(Z_rct))
        H_target_t = torch.tensor(H_target, dtype=torch.float32, device=device)
    elif align_mode in ("impute_zv", "zv_impute", "phi_o_impute"):
        if align_ref is None:
            raise ValueError("align_ref required for impute_zv alignment")
        if isinstance(align_ref, np.ndarray):
            H_target_t = torch.tensor(align_ref, dtype=torch.float32, device=device)
        else:
            H_target_t = align_ref
    elif align_mode in ("mmd", "rbf_mmd"):
        H_target_t = None
    else:
        raise ValueError(f"Unknown align_mode: {align_mode}")

    u_net.train()
    delta_1.train()
    delta_0.train()

    for epoch_idx in range(int(epochs)):
        perm = torch.randperm(n, device=device)
        for start in range(0, n, int(batch_size)):
            idx = perm[start : start + int(batch_size)]
            if idx.numel() < 2:
                continue
            z_b = Z_t[idx]
            u_b = U_t[idx]
            a_b = A_t[idx]
            y_b = Y_t[idx]

            h = out_net(torch.cat([z_net(z_b), u_net(u_b)], dim=-1))
            mu1_os = head_1(h).squeeze(-1)
            mu0_os = head_0(h).squeeze(-1)
            d1 = delta_1(h).squeeze(-1)
            d0 = delta_0(h).squeeze(-1)
            mu1_cal = mu1_os + d1
            mu0_cal = mu0_os + d0
            pred = torch.where(a_b == 1, mu1_cal, mu0_cal)
            cal_loss = nn.functional.mse_loss(pred, y_b)

            if lambda_align <= 0:
                loss = cal_loss
            else:
                if H_target_t is not None:
                    align_loss = nn.functional.mse_loss(h, H_target_t[idx])
                else:
                    os_idx = torch.randperm(int(H_os_t.shape[0]), device=device)[: min(idx.numel(), n_os_align)]
                    h_os_b = H_os_t[os_idx]
                    align_loss = _rbf_mmd_torch(h, h_os_b)
                loss = cal_loss + float(lambda_align) * align_loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    u_net.eval()
    delta_1.eval()
    delta_0.eval()
    z_net.eval()
    out_net.eval()
    return u_net, delta_1, delta_0, u_scaler


def _estimate_impl(
    os_data,
    rct_data,
    *,
    n_folds: int,
    random_state: int,
    embed_dim: int,
    lambda_align: float,
    stage1_epochs: int,
    stage2_epochs: int,
    cate_alpha: float,
    return_outcome_mse: bool = False,
):
    if not HAS_TORCH:
        raise ImportError("PyTorch required for MOSAIC-NN")

    arch = _env_str("MOSAIC_NN_ARCH", "single").strip().lower()
    if arch in ("two_tower", "twotower", "shared_z", "two-tower"):
        return _estimate_impl_two_tower(
            os_data,
            rct_data,
            n_folds=n_folds,
            random_state=random_state,
            embed_dim=embed_dim,
            lambda_align=lambda_align,
            stage1_epochs=stage1_epochs,
            stage2_epochs=stage2_epochs,
            cate_alpha=cate_alpha,
            return_outcome_mse=return_outcome_mse,
        )

    device = _get_device(random_state=random_state)
    align_mode = _env_str("MOSAIC_NN_ALIGN_MODE", "cond_mean")
    post_calibrate = _env_str("MOSAIC_NN_POST_CALIBRATE", "1").strip().lower() in ("1", "true", "yes")

    X_rct = concat_uz(rct_data)
    A_rct = rct_data["A"]
    Y_rct = rct_data["Y"]
    Z_rct_all = np.asarray(rct_data["Z"], dtype=float)

    Z_os = os_data["Z"]
    V_os = os_data["V"]
    A_os = os_data["A"]
    Y_os = os_data["Y"]

    phi_o, head_1, head_0, scaler_os = _train_stage1(
        Z_os,
        V_os,
        A_os,
        Y_os,
        embed_dim,
        device,
        lr=1e-3,
        epochs=stage1_epochs,
        batch_size=256,
        max_os_samples=8000,
        seed=random_state,
    )

    with torch.no_grad():
        X_os_zv = np.hstack([Z_os, V_os])
        X_os_scaled = scaler_os.transform(X_os_zv)
        H_os_t = phi_o(torch.tensor(X_os_scaled, dtype=torch.float32, device=device))

    diag_on = diagnostics_enabled() and "V_hidden" in rct_data
    diag_true_sum = 0.0
    diag_n = 0
    os_noise_mse = np.nan
    raw_se_sum = 0.0
    raw_se_n = 0
    V_hidden_all = None
    H_os_np = H_os_t.detach().cpu().numpy()
    H_rct_diag = np.full((X_rct.shape[0], int(embed_dim)), np.nan, dtype=float)
    if diag_on:
        V_hidden_all = np.asarray(rct_data["V_hidden"], dtype=float)
        if V_hidden_all.shape[0] != X_rct.shape[0]:
            diag_on = False
        else:
            with torch.no_grad():
                mu1_os = head_1(H_os_t).squeeze(-1)
                mu0_os = head_0(H_os_t).squeeze(-1)
                A_os_t = torch.tensor(A_os, dtype=torch.float32, device=device)
                Y_os_t = torch.tensor(Y_os, dtype=torch.float32, device=device)
                yhat_os = torch.where(A_os_t == 1, mu1_os, mu0_os)
                os_noise_mse = float(torch.mean((Y_os_t - yhat_os) ** 2).detach().cpu().numpy())

    align_ref = None
    align_mode_l = str(align_mode).strip().lower()
    if align_mode_l in ("cond_mean", "conditional_mean", "z_cond_mean"):
        # Fit Z -> E[h_o(Z,V) | Z] once (shared across RCT folds).
        z_scaler = StandardScaler().fit(np.asarray(Z_os, dtype=float))
        z_to_h = Ridge(alpha=1.0).fit(z_scaler.transform(Z_os), H_os_np)
        align_ref = (z_scaler, z_to_h, int(Z_os.shape[1]))
    elif align_mode_l in ("impute_zv", "zv_impute", "phi_o_impute"):
        # Align to the OS embedding manifold by imputing V from Z and then
        # passing (Z, V_hat) through the transferred OS encoder φ_o.
        imputer = Ridge(alpha=1.0).fit(np.asarray(Z_os, dtype=float), np.asarray(V_os, dtype=float))
        V_hat_all = imputer.predict(Z_rct_all)
        X_rct_zvhat = np.hstack([Z_rct_all, V_hat_all])
        with torch.no_grad():
            X_rct_zvhat_scaled = scaler_os.transform(X_rct_zvhat)
            align_ref = phi_o(torch.tensor(X_rct_zvhat_scaled, dtype=torch.float32, device=device))

    pseudo = np.zeros(X_rct.shape[0], dtype=float)
    folds = make_folds(X_rct.shape[0], n_folds=n_folds, seed=random_state)
    se_sum = 0.0
    se_n = 0

    for k, (tr, va) in enumerate(folds):
        fold_align_ref = align_ref
        if align_mode_l in ("impute_zv", "zv_impute", "phi_o_impute") and align_ref is not None:
            tr_idx = torch.tensor(tr, dtype=torch.long, device=align_ref.device)
            fold_align_ref = align_ref.index_select(0, tr_idx)

        phi_r, delta_1, delta_0, scaler_rct = _train_stage2(
            head_1,
            head_0,
            H_os_t,
            X_rct[tr],
            A_rct[tr],
            Y_rct[tr],
            embed_dim,
            device,
            lambda_align=lambda_align,
            lr=1e-3,
            epochs=stage2_epochs,
            batch_size=128,
            seed=random_state + 1000 + k,
            align_mode=align_mode,
            align_ref=fold_align_ref,
        )

        def _predict_mu_cal(X):
            X_scaled = scaler_rct.transform(X)
            with torch.no_grad():
                h = phi_r(torch.tensor(X_scaled, dtype=torch.float32, device=device))
                base_mu1 = head_1(h).squeeze(-1)
                base_mu0 = head_0(h).squeeze(-1)
                d1 = delta_1(h).squeeze(-1)
                d0 = delta_0(h).squeeze(-1)
            mu1 = (base_mu1 + d1).cpu().numpy()
            mu0 = (base_mu0 + d0).cpu().numpy()
            return mu1, mu0

        mu1_cal_tr, mu0_cal_tr = _predict_mu_cal(X_rct[tr])
        mu1_cal_va, mu0_cal_va = _predict_mu_cal(X_rct[va])

        if post_calibrate:
            mu1_val, mu0_val = calibrate_and_blend(
                X_train=X_rct[tr],
                X_val=X_rct[va],
                A_train=A_rct[tr],
                Y_train=Y_rct[tr],
                base_mu1_train=mu1_cal_tr,
                base_mu0_train=mu0_cal_tr,
                base_mu1_val=mu1_cal_va,
                base_mu0_val=mu0_cal_va,
                random_state=random_state + k,
                blend_bias=0.0,
            )
        else:
            mu1_val, mu0_val = mu1_cal_va, mu0_cal_va
        y_pred = np.where(A_rct[va] == 1, mu1_val, mu0_val)
        resid = y_pred - Y_rct[va]
        se_sum += float(np.sum(resid**2))
        se_n += int(resid.shape[0])
        pseudo[va] = doubly_robust_pseudo(Y_rct[va], A_rct[va], mu1_val, mu0_val, p1=0.5)

        if diag_on and V_hidden_all is not None:
            with torch.no_grad():
                X_va_scaled = scaler_rct.transform(X_rct[va])
                h_r_va = phi_r(torch.tensor(X_va_scaled, dtype=torch.float32, device=device))
                raw_mu1_va = head_1(h_r_va).squeeze(-1).detach().cpu().numpy()
                raw_mu0_va = head_0(h_r_va).squeeze(-1).detach().cpu().numpy()
                raw_pred = np.where(A_rct[va] == 1, raw_mu1_va, raw_mu0_va)
                raw_resid = raw_pred - Y_rct[va]
                raw_se_sum += float(np.sum(raw_resid**2))
                raw_se_n += int(raw_resid.shape[0])
                X_zv_true = np.hstack([Z_rct_all[va], V_hidden_all[va]])
                X_zv_true_scaled = scaler_os.transform(X_zv_true)
                h_o_true = phi_o(torch.tensor(X_zv_true_scaled, dtype=torch.float32, device=device))
                true_loss = torch.sum((h_o_true - h_r_va) ** 2, dim=1)

            n_va = int(len(va))
            H_rct_diag[va] = h_r_va.detach().cpu().numpy()
            diag_true_sum += float(torch.sum(true_loss).detach().cpu().numpy())
            diag_n += n_va

    tau_hat = np.zeros(X_rct.shape[0], dtype=float)
    cate_model_type = _env_str("MOSAIC_NN_CATE_MODEL", "lasso").strip().lower()
    if cate_model_type in ("mlp", "nn", "torch"):
        for k, (tr, va) in enumerate(folds):
            tau_hat[va] = _fit_cate_mlp(
                X_rct[tr],
                pseudo[tr],
                X_rct[va],
                device=device,
                seed=random_state + 10_000 + k,
            )
    else:
        for k, (tr, va) in enumerate(folds):
            cate_model = fit_regressor(
                X_rct[tr],
                pseudo[tr],
                kind="lasso",
                alpha=cate_alpha,
                random_state=random_state + 100 + k,
            )
            tau_hat[va] = cate_model.predict(X_rct[va])

    if return_outcome_mse:
        outcome_mse = float(se_sum / max(se_n, 1))
        return tau_hat, outcome_mse

    if diag_on and diag_n > 0:
        outcome_mse = float(se_sum / max(se_n, 1))
        proxy_terms = _embedding_bound_terms_np(H_rct_diag, H_os_np, Z_rct_all, Z_os)
        raw_outcome_mse = float(raw_se_sum / max(raw_se_n, 1))
        write_jsonl(
            {
                "method": "CALM-NN",
                "random_state": int(random_state),
                "embed_dim": int(embed_dim),
                "lambda_align": float(lambda_align),
                "align_mode": str(align_mode),
                "architecture": "single",
                "true_rphi2": float(diag_true_sum / diag_n),
                **proxy_terms,
                "proxy_a_alignment_loss": proxy_terms["proxy_a_bound_sum"],
                "proxy_b_cross_source_residual": float(raw_outcome_mse - os_noise_mse),
                "proxy_b_raw_cross_source_residual": float(raw_outcome_mse - os_noise_mse),
                "proxy_b_calibrated_cross_source_residual": float(outcome_mse - os_noise_mse),
                "rct_outcome_mse": raw_outcome_mse,
                "rct_raw_outcome_mse": raw_outcome_mse,
                "rct_calibrated_outcome_mse": outcome_mse,
                "os_noise_mse": float(os_noise_mse),
            }
        )

    return tau_hat


def _estimate_impl_two_tower(
    os_data,
    rct_data,
    *,
    n_folds: int,
    random_state: int,
    embed_dim: int,
    lambda_align: float,
    stage1_epochs: int,
    stage2_epochs: int,
    cate_alpha: float,
    return_outcome_mse: bool = False,
):
    if not HAS_TORCH:  # pragma: no cover
        raise ImportError("PyTorch required for MOSAIC-NN")

    device = _get_device(random_state=random_state)
    align_mode = _env_str("MOSAIC_NN_ALIGN_MODE", "none")
    post_calibrate = _env_str("MOSAIC_NN_POST_CALIBRATE", "1").strip().lower() in ("1", "true", "yes")

    U_rct = np.asarray(rct_data["U"], dtype=float)
    Z_rct = np.asarray(rct_data["Z"], dtype=float)
    A_rct = np.asarray(rct_data["A"], dtype=int)
    Y_rct = np.asarray(rct_data["Y"], dtype=float)
    X_rct = concat_uz(rct_data)

    Z_os = np.asarray(os_data["Z"], dtype=float)
    V_os = np.asarray(os_data["V"], dtype=float)
    A_os = np.asarray(os_data["A"], dtype=int)
    Y_os = np.asarray(os_data["Y"], dtype=float)

    encoder_o, head_1, head_0, z_scaler, v_scaler = _train_stage1_two_tower(
        Z_os,
        V_os,
        A_os,
        Y_os,
        embed_dim=int(embed_dim),
        device=device,
        lr=1e-3,
        epochs=int(stage1_epochs),
        batch_size=256,
        max_os_samples=8000,
        seed=random_state,
    )

    with torch.no_grad():
        Z_os_t = torch.tensor(z_scaler.transform(Z_os), dtype=torch.float32, device=device)
        V_os_t = torch.tensor(v_scaler.transform(V_os), dtype=torch.float32, device=device)
        H_os_t = encoder_o(Z_os_t, V_os_t)

    align_ref = None
    align_mode_l = str(align_mode).strip().lower()
    if align_mode_l in ("cond_mean", "conditional_mean", "z_cond_mean"):
        H_os_np = H_os_t.detach().cpu().numpy()
        z_to_h = Ridge(alpha=1.0).fit(z_scaler.transform(Z_os), H_os_np)
        align_ref = z_to_h
    elif align_mode_l in ("impute_zv", "zv_impute", "phi_o_impute"):
        imputer = Ridge(alpha=1.0).fit(Z_os, V_os)
        V_hat_all = imputer.predict(Z_rct)
        with torch.no_grad():
            Z_rct_t = torch.tensor(z_scaler.transform(Z_rct), dtype=torch.float32, device=device)
            V_hat_t = torch.tensor(v_scaler.transform(V_hat_all), dtype=torch.float32, device=device)
            align_ref = encoder_o(Z_rct_t, V_hat_t)

    pseudo = np.zeros(int(X_rct.shape[0]), dtype=float)
    folds = make_folds(int(X_rct.shape[0]), n_folds=n_folds, seed=random_state)
    se_sum = 0.0
    se_n = 0

    for k, (tr, va) in enumerate(folds):
        fold_align_ref = align_ref
        if align_mode_l in ("impute_zv", "zv_impute", "phi_o_impute") and align_ref is not None:
            tr_idx = torch.tensor(tr, dtype=torch.long, device=align_ref.device)
            fold_align_ref = align_ref.index_select(0, tr_idx)

        u_net, delta_1, delta_0, u_scaler = _train_stage2_two_tower(
            encoder_o,
            head_1,
            head_0,
            H_os_t,
            U_rct[tr],
            Z_rct[tr],
            A_rct[tr],
            Y_rct[tr],
            embed_dim=int(embed_dim),
            device=device,
            z_scaler=z_scaler,
            lambda_align=float(lambda_align),
            lr=1e-3,
            epochs=int(stage2_epochs),
            batch_size=128,
            seed=random_state + 1000 + k,
            align_mode=align_mode,
            align_ref=fold_align_ref,
        )

        def _predict_mu_cal(U, Z):
            Z_scaled = z_scaler.transform(np.asarray(Z, dtype=float))
            U_scaled = u_scaler.transform(np.asarray(U, dtype=float))
            with torch.no_grad():
                z_t = torch.tensor(Z_scaled, dtype=torch.float32, device=device)
                u_t = torch.tensor(U_scaled, dtype=torch.float32, device=device)
                h = encoder_o.out_net(torch.cat([encoder_o.z_net(z_t), u_net(u_t)], dim=-1))
                base_mu1 = head_1(h).squeeze(-1)
                base_mu0 = head_0(h).squeeze(-1)
                d1 = delta_1(h).squeeze(-1)
                d0 = delta_0(h).squeeze(-1)
            mu1 = (base_mu1 + d1).cpu().numpy()
            mu0 = (base_mu0 + d0).cpu().numpy()
            return mu1, mu0

        mu1_cal_tr, mu0_cal_tr = _predict_mu_cal(U_rct[tr], Z_rct[tr])
        mu1_cal_va, mu0_cal_va = _predict_mu_cal(U_rct[va], Z_rct[va])

        if post_calibrate:
            mu1_val, mu0_val = calibrate_and_blend(
                X_train=X_rct[tr],
                X_val=X_rct[va],
                A_train=A_rct[tr],
                Y_train=Y_rct[tr],
                base_mu1_train=mu1_cal_tr,
                base_mu0_train=mu0_cal_tr,
                base_mu1_val=mu1_cal_va,
                base_mu0_val=mu0_cal_va,
                random_state=random_state + k,
                blend_bias=0.0,
            )
        else:
            mu1_val, mu0_val = mu1_cal_va, mu0_cal_va

        y_pred = np.where(A_rct[va] == 1, mu1_val, mu0_val)
        resid = y_pred - Y_rct[va]
        se_sum += float(np.sum(resid**2))
        se_n += int(resid.shape[0])
        pseudo[va] = doubly_robust_pseudo(Y_rct[va], A_rct[va], mu1_val, mu0_val, p1=0.5)

    tau_hat = np.zeros(int(X_rct.shape[0]), dtype=float)
    cate_model_type = _env_str("MOSAIC_NN_CATE_MODEL", "lasso").strip().lower()
    if cate_model_type in ("mlp", "nn", "torch"):
        for k, (tr, va) in enumerate(folds):
            tau_hat[va] = _fit_cate_mlp(
                X_rct[tr],
                pseudo[tr],
                X_rct[va],
                device=device,
                seed=random_state + 10_000 + k,
            )
    else:
        for k, (tr, va) in enumerate(folds):
            cate_model = fit_regressor(
                X_rct[tr],
                pseudo[tr],
                kind="lasso",
                alpha=cate_alpha,
                random_state=random_state + 100 + k,
            )
            tau_hat[va] = cate_model.predict(X_rct[va])

    if return_outcome_mse:
        outcome_mse = float(se_sum / max(se_n, 1))
        return tau_hat, outcome_mse

    return tau_hat


def estimate_with_cv(
    os_data,
    rct_data,
    *,
    n_folds: int = 5,
    random_state: int = 0,
    cate_alpha: float = 0.02,
    tune: bool = False,
):
    """
    Optional internal CV for NN hyperparameters.

    By default, uses fixed strong settings to keep runtime tractable.
    """
    if not tune:
        return _estimate_impl(
            os_data,
            rct_data,
            n_folds=n_folds,
            random_state=random_state,
            embed_dim=8,
            lambda_align=1.0,
            stage1_epochs=100,
            stage2_epochs=60,
            cate_alpha=cate_alpha,
        )

    best_score = float("inf")
    best_cfg = (8, 1.0, 100, 60)
    for embed_dim in [5, 8, 12]:
        for lambda_align in [0.1, 0.5, 1.0, 2.0]:
            for stage1_epochs in [50, 100]:
                for stage2_epochs in [30, 60]:
                    _, outcome_mse = _estimate_impl(
                        os_data,
                        rct_data,
                        n_folds=3,
                        random_state=random_state + embed_dim,
                        embed_dim=embed_dim,
                        lambda_align=lambda_align,
                        stage1_epochs=stage1_epochs,
                        stage2_epochs=stage2_epochs,
                        cate_alpha=cate_alpha,
                        return_outcome_mse=True,
                    )
                    score = float(outcome_mse)
                    if score < best_score:
                        best_score = score
                        best_cfg = (embed_dim, lambda_align, stage1_epochs, stage2_epochs)

    return _estimate_impl(
        os_data,
        rct_data,
        n_folds=n_folds,
        random_state=random_state,
        embed_dim=int(best_cfg[0]),
        lambda_align=float(best_cfg[1]),
        stage1_epochs=int(best_cfg[2]),
        stage2_epochs=int(best_cfg[3]),
        cate_alpha=cate_alpha,
    )


def estimate(
    os_data,
    rct_data,
    *,
    n_folds: int = 5,
    random_state: int = 0,
    embed_dim: int = 8,
    lambda_align: float = 1.0,
    stage1_epochs: int = 100,
    stage2_epochs: int = 60,
    cate_alpha: float = 0.02,
    tune: bool = False,
):
    # Optional env overrides to make sweep scripts easy without code edits.
    if "MOSAIC_NN_EMBED_DIM" in os.environ:
        embed_dim = int(_env_int("MOSAIC_NN_EMBED_DIM", embed_dim))
    if "MOSAIC_NN_LAMBDA_ALIGN" in os.environ:
        lambda_align = float(_env_float("MOSAIC_NN_LAMBDA_ALIGN", lambda_align))
    if "MOSAIC_NN_STAGE1_EPOCHS" in os.environ:
        stage1_epochs = int(_env_int("MOSAIC_NN_STAGE1_EPOCHS", stage1_epochs))
    if "MOSAIC_NN_STAGE2_EPOCHS" in os.environ:
        stage2_epochs = int(_env_int("MOSAIC_NN_STAGE2_EPOCHS", stage2_epochs))
    if "MOSAIC_NN_CATE_ALPHA" in os.environ:
        cate_alpha = float(_env_float("MOSAIC_NN_CATE_ALPHA", cate_alpha))

    tune_env = os.environ.get("MOSAIC_NN_TUNE", "0").strip().lower() in ("1", "true", "yes")
    if tune or tune_env:
        return estimate_with_cv(
            os_data,
            rct_data,
            n_folds=n_folds,
            random_state=random_state,
            cate_alpha=cate_alpha,
            tune=True,
        )

    return _estimate_impl(
        os_data,
        rct_data,
        n_folds=n_folds,
        random_state=random_state,
        embed_dim=embed_dim,
        lambda_align=lambda_align,
        stage1_epochs=stage1_epochs,
        stage2_epochs=stage2_epochs,
        cate_alpha=cate_alpha,
    )
