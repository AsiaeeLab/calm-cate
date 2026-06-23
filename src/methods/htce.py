"""HTCE baselines (faithful implementation via vendored HTCE-learners).

Implements cross-fit evaluation on the RCT sample to avoid outcome leakage:
- For each RCT fold, train HTCE on (all OS) + (RCT train fold), then predict CATE
  on the held-out RCT fold.

Device/runtime controls (env vars):
- `MOSAIC_DEVICE=cpu|cuda|cuda:0|cuda:1|auto` (shared with MOSAIC-NN)
- `HTCE_N_ITER` (default: 2000)
- `HTCE_N_ITER_MIN` (default: 50)
- `HTCE_LR` (default: 3e-4)
- `HTCE_LR_T` (default: HTCE_LR)
- `HTCE_BATCH_SIZE` (default: 256)
- `HTCE_PATIENCE` (default: 15)
- `HTCE_VAL_SPLIT` (default: 0.3)
"""

from __future__ import annotations

import os

import numpy as np
from sklearn.preprocessing import StandardScaler

from ..third_party.htce.htce_learners.htce_one_step_learners import HTCE_TLearner
from ..third_party.htce.htce_learners.htce_two_step_learners import HTCE_DRLearner
from ..third_party.htce.htce_utils import enable_reproducible_results
from ..third_party.htce.torch_device import DEVICE
from ..utils import make_folds

try:
    import torch

    HAS_TORCH = True
except ImportError:  # pragma: no cover
    HAS_TORCH = False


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


def _get_htce_hparams(*, random_state: int) -> dict:
    lr = _env_float("HTCE_LR", 3e-4)
    lr_t = _env_float("HTCE_LR_T", lr)
    return {
        "n_iter": _env_int("HTCE_N_ITER", 2000),
        "n_iter_min": _env_int("HTCE_N_ITER_MIN", 50),
        "lr": lr,
        "lr_t": lr_t,
        "batch_size": _env_int("HTCE_BATCH_SIZE", 256),
        "patience": _env_int("HTCE_PATIENCE", 15),
        "val_split_prop": _env_float("HTCE_VAL_SPLIT", 0.3),
        "nonlin": os.environ.get("HTCE_NONLIN", "elu").strip().lower(),
        "weight_decay": _env_float("HTCE_WEIGHT_DECAY", 1e-4),
        "weight_decay_t": _env_float("HTCE_WEIGHT_DECAY_T", _env_float("HTCE_WEIGHT_DECAY", 1e-4)),
        "n_layers_r_shared": _env_int("HTCE_LAYERS_SHARED", 1),
        "n_units_r_shared": _env_int("HTCE_UNITS_SHARED", 100),
        "penalty_disc": _env_float("HTCE_PENALTY_DISC", 0.0),
        "n_layers_out": _env_int("HTCE_LAYERS_OUT", 2),
        "n_layers_out_t": _env_int("HTCE_LAYERS_OUT_T", _env_int("HTCE_LAYERS_OUT", 2)),
        "n_units_out": _env_int("HTCE_UNITS_OUT", 100),
        "n_units_out_t": _env_int("HTCE_UNITS_OUT_T", _env_int("HTCE_UNITS_OUT", 100)),
        "seed": int(random_state),
    }


def _fit_scalers(
    Z_os: np.ndarray,
    V_os: np.ndarray,
    Z_rct_tr: np.ndarray,
    U_rct_tr: np.ndarray,
) -> tuple[StandardScaler, StandardScaler, StandardScaler]:
    z_scaler = StandardScaler().fit(np.vstack([Z_os, Z_rct_tr]))
    v_scaler = StandardScaler().fit(V_os)
    u_scaler = StandardScaler().fit(U_rct_tr)
    return z_scaler, v_scaler, u_scaler


def estimate_htce_t(
    os_data,
    rct_data,
    *,
    n_folds: int = 5,
    random_state: int = 0,
):
    """HTCE T-learner baseline (Bica & van der Schaar), cross-fit on RCT folds."""
    if not HAS_TORCH:  # pragma: no cover
        raise ImportError("PyTorch required for HTCE baselines")

    Z_os = np.asarray(os_data["Z"], dtype=float)
    V_os = np.asarray(os_data["V"], dtype=float)
    A_os = np.asarray(os_data["A"], dtype=int)
    Y_os = np.asarray(os_data["Y"], dtype=float)

    Z_rct = np.asarray(rct_data["Z"], dtype=float)
    U_rct = np.asarray(rct_data["U"], dtype=float)
    A_rct = np.asarray(rct_data["A"], dtype=int)
    Y_rct = np.asarray(rct_data["Y"], dtype=float)

    w_os = (A_os == 1).astype(int)
    w_rct = (A_rct == 1).astype(int)

    hparams = _get_htce_hparams(random_state=random_state)
    folds = make_folds(U_rct.shape[0], n_folds=n_folds, seed=random_state)

    tau_hat = np.zeros(U_rct.shape[0], dtype=float)
    for k, (tr, va) in enumerate(folds):
        fold_seed = int(random_state + 1_000 * k + 7)
        enable_reproducible_results(fold_seed)

        z_scaler, v_scaler, u_scaler = _fit_scalers(Z_os, V_os, Z_rct[tr], U_rct[tr])

        learner = HTCE_TLearner(
            name=f"HTCE-T/fold{k}",
            n_unit_in_shared=Z_os.shape[1],
            n_unit_in_source_specific=V_os.shape[1],
            n_unit_in_target_specific=U_rct.shape[1],
            binary_y=False,
            n_layers_r_shared=int(hparams["n_layers_r_shared"]),
            n_units_r_shared=int(hparams["n_units_r_shared"]),
            weight_decay=float(hparams["weight_decay"]),
            lr=float(hparams["lr"]),
            n_iter=int(hparams["n_iter"]),
            n_iter_min=int(hparams["n_iter_min"]),
            batch_size=int(hparams["batch_size"]),
            val_split_prop=float(hparams["val_split_prop"]),
            patience=int(hparams["patience"]),
            seed=fold_seed,
            nonlin=str(hparams["nonlin"]),
            penalty_disc=float(hparams["penalty_disc"]),
            early_stopping=True,
            n_iter_print=500,
        )

        learner.train(
            X_source_specific=v_scaler.transform(V_os),
            X_source_shared=z_scaler.transform(Z_os),
            X_target_specific=u_scaler.transform(U_rct[tr]),
            X_target_shared=z_scaler.transform(Z_rct[tr]),
            y_source=Y_os,
            y_target=Y_rct[tr],
            w_source=w_os,
            w_target=w_rct[tr],
        )

        with torch.no_grad():
            pred = learner.predict(u_scaler.transform(U_rct[va]), z_scaler.transform(Z_rct[va]), env="target")
        tau_hat[va] = pred.detach().cpu().numpy()

        del learner
        if DEVICE.type == "cuda":  # pragma: no cover
            torch.cuda.empty_cache()

    return tau_hat


def estimate_htce_dr(
    os_data,
    rct_data,
    *,
    n_folds: int = 5,
    random_state: int = 0,
):
    """HTCE DR-learner baseline (Bica & van der Schaar), cross-fit on RCT folds."""
    if not HAS_TORCH:  # pragma: no cover
        raise ImportError("PyTorch required for HTCE baselines")

    Z_os = np.asarray(os_data["Z"], dtype=float)
    V_os = np.asarray(os_data["V"], dtype=float)
    A_os = np.asarray(os_data["A"], dtype=int)
    Y_os = np.asarray(os_data["Y"], dtype=float)

    Z_rct = np.asarray(rct_data["Z"], dtype=float)
    U_rct = np.asarray(rct_data["U"], dtype=float)
    A_rct = np.asarray(rct_data["A"], dtype=int)
    Y_rct = np.asarray(rct_data["Y"], dtype=float)

    w_os = (A_os == 1).astype(int)
    w_rct = (A_rct == 1).astype(int)

    hparams = _get_htce_hparams(random_state=random_state)
    folds = make_folds(U_rct.shape[0], n_folds=n_folds, seed=random_state)

    tau_hat = np.zeros(U_rct.shape[0], dtype=float)
    for k, (tr, va) in enumerate(folds):
        fold_seed = int(random_state + 1_000 * k + 19)
        enable_reproducible_results(fold_seed)

        z_scaler, v_scaler, u_scaler = _fit_scalers(Z_os, V_os, Z_rct[tr], U_rct[tr])

        learner = HTCE_DRLearner(
            name=f"HTCE-DR/fold{k}",
            n_unit_in_shared=Z_os.shape[1],
            n_unit_in_source_specific=V_os.shape[1],
            n_unit_in_target_specific=U_rct.shape[1],
            binary_y=False,
            n_layers_out=int(hparams["n_layers_out"]),
            n_layers_out_t=int(hparams["n_layers_out_t"]),
            n_units_out=int(hparams["n_units_out"]),
            n_units_out_t=int(hparams["n_units_out_t"]),
            weight_decay=float(hparams["weight_decay"]),
            weight_decay_t=float(hparams["weight_decay_t"]),
            lr=float(hparams["lr"]),
            lr_t=float(hparams["lr_t"]),
            n_iter=int(hparams["n_iter"]),
            n_iter_min=int(hparams["n_iter_min"]),
            batch_size=int(hparams["batch_size"]),
            val_split_prop=float(hparams["val_split_prop"]),
            patience=int(hparams["patience"]),
            seed=fold_seed,
            nonlin=str(hparams["nonlin"]),
            early_stopping=True,
            n_iter_print=500,
            weighting_strategy="prop",
        )

        learner.train(
            X_source_specific=v_scaler.transform(V_os),
            X_source_shared=z_scaler.transform(Z_os),
            X_target_specific=u_scaler.transform(U_rct[tr]),
            X_target_shared=z_scaler.transform(Z_rct[tr]),
            y_source=Y_os,
            y_target=Y_rct[tr],
            w_source=w_os,
            w_target=w_rct[tr],
        )

        with torch.no_grad():
            pred = learner.predict(u_scaler.transform(U_rct[va]), z_scaler.transform(Z_rct[va]), env="target")
        tau_hat[va] = pred.detach().cpu().numpy()

        del learner
        if DEVICE.type == "cuda":  # pragma: no cover
            torch.cuda.empty_cache()

    return tau_hat
