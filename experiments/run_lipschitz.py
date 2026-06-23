from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.dgp import generate_data
from src.datasets.gps import load_calm_split
from src.methods import mosaic_nn
from src.utils import concat_uz


def _linear_norm(module) -> float:
    return float(mosaic_nn.torch.linalg.matrix_norm(module.weight.detach(), ord=2).cpu().numpy())


def _layernorm_bound(module) -> float:
    weight = getattr(module, "weight", None)
    scale = 1.0 if weight is None else float(mosaic_nn.torch.max(mosaic_nn.torch.abs(weight.detach())).cpu().numpy())
    eps = float(getattr(module, "eps", 1e-5))
    return scale / float(np.sqrt(max(eps, 1e-12)))


def _module_lipschitz(module, prefix: str = "") -> tuple[float, list[dict]]:
    torch = mosaic_nn.torch
    nn = mosaic_nn.nn

    if isinstance(module, nn.Linear):
        norm = _linear_norm(module)
        return norm, [{"layer": prefix or "linear", "type": "Linear", "norm": norm}]
    if isinstance(module, nn.ReLU):
        return 1.0, [{"layer": prefix or "relu", "type": "ReLU", "norm": 1.0}]
    if isinstance(module, nn.Dropout):
        return 1.0, [{"layer": prefix or "dropout", "type": "Dropout(eval)", "norm": 1.0}]
    if isinstance(module, nn.BatchNorm1d):
        weight = module.weight.detach() if module.weight is not None else torch.ones_like(module.running_var)
        running_var = module.running_var.detach()
        eps = float(module.eps)
        norm = float(torch.max(torch.abs(weight) / torch.sqrt(running_var + eps)).cpu().numpy())
        return norm, [{"layer": prefix or "batchnorm", "type": "BatchNorm1d(eval)", "norm": norm}]
    if isinstance(module, nn.LayerNorm):
        norm = _layernorm_bound(module)
        return norm, [{"layer": prefix or "layernorm", "type": "LayerNorm(conservative)", "norm": norm}]
    if isinstance(module, mosaic_nn._ResBlock):
        fc1_norm = _linear_norm(module.fc1)
        fc2_norm = _linear_norm(module.fc2)
        dropout_norm = 1.0
        norm_bound = _layernorm_bound(module.norm) * (1.0 + fc2_norm * dropout_norm * fc1_norm)
        layers = [
            {"layer": f"{prefix}.fc1" if prefix else "resblock.fc1", "type": "Linear", "norm": fc1_norm},
            {"layer": f"{prefix}.relu" if prefix else "resblock.relu", "type": "ReLU", "norm": 1.0},
            {"layer": f"{prefix}.dropout" if prefix else "resblock.dropout", "type": "Dropout(eval)", "norm": 1.0},
            {"layer": f"{prefix}.fc2" if prefix else "resblock.fc2", "type": "Linear", "norm": fc2_norm},
            {"layer": f"{prefix}.skip_plus_block" if prefix else "resblock.skip_plus_block", "type": "Residual", "norm": 1.0 + fc2_norm * fc1_norm},
            {"layer": f"{prefix}.norm" if prefix else "resblock.norm", "type": "LayerNorm(conservative)", "norm": _layernorm_bound(module.norm)},
        ]
        return float(norm_bound), layers
    if isinstance(module, nn.Sequential):
        product = 1.0
        layers: list[dict] = []
        for name, child in module.named_children():
            child_prefix = f"{prefix}.{name}" if prefix else str(name)
            child_norm, child_layers = _module_lipschitz(child, child_prefix)
            product *= child_norm
            layers.extend(child_layers)
        return float(product), layers

    product = 1.0
    layers: list[dict] = []
    children = list(module.named_children())
    if not children:
        return 1.0, [{"layer": prefix or module.__class__.__name__, "type": module.__class__.__name__, "norm": 1.0}]
    for name, child in children:
        child_prefix = f"{prefix}.{name}" if prefix else str(name)
        child_norm, child_layers = _module_lipschitz(child, child_prefix)
        product *= child_norm
        layers.extend(child_layers)
    return float(product), layers


def _row(setting: str, map_name: str, module, *, notes: str) -> dict:
    product, layers = _module_lipschitz(module, map_name)
    linear_norms = [item["norm"] for item in layers if item["type"] == "Linear"]
    return {
        "setting": setting,
        "map": map_name,
        "n_layers_counted": int(len(layers)),
        "linear_layer_norms": json.dumps(linear_norms),
        "per_layer_bounds": json.dumps(layers),
        "spectral_product_bound": float(product),
        "notes": notes,
    }


def _train_single_setting(setting_name: str, os_data: dict, rct_data: dict, *, seed: int) -> list[dict]:
    if not mosaic_nn.HAS_TORCH:
        raise ImportError("PyTorch required for CALM-NN Lipschitz diagnostics")
    torch = mosaic_nn.torch

    device = mosaic_nn._get_device(random_state=seed)
    Z_os = np.asarray(os_data["Z"], dtype=float)
    V_os = np.asarray(os_data["V"], dtype=float)
    A_os = np.asarray(os_data["A"], dtype=float)
    Y_os = np.asarray(os_data["Y"], dtype=float)
    X_rct = concat_uz(rct_data)
    A_rct = np.asarray(rct_data["A"], dtype=float)
    Y_rct = np.asarray(rct_data["Y"], dtype=float)
    Z_rct = np.asarray(rct_data["Z"], dtype=float)

    embed_dim = int(mosaic_nn._env_int("LIPSCHITZ_EMBED_DIM", 8))
    stage1_epochs = int(mosaic_nn._env_int("LIPSCHITZ_STAGE1_EPOCHS", 100))
    stage2_epochs = int(mosaic_nn._env_int("LIPSCHITZ_STAGE2_EPOCHS", 60))

    phi_o, head_1, head_0, scaler_os = mosaic_nn._train_stage1(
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
        seed=seed,
    )

    with torch.no_grad():
        X_os_zv = np.hstack([Z_os, V_os])
        H_os_t = phi_o(torch.tensor(scaler_os.transform(X_os_zv), dtype=torch.float32, device=device))
    H_os_np = H_os_t.detach().cpu().numpy()
    z_scaler = mosaic_nn.StandardScaler().fit(Z_os)
    z_to_h = mosaic_nn.Ridge(alpha=1.0).fit(z_scaler.transform(Z_os), H_os_np)
    align_ref = (z_scaler, z_to_h, int(Z_os.shape[1]))

    phi_r, delta_1, delta_0, _ = mosaic_nn._train_stage2(
        head_1,
        head_0,
        H_os_t,
        X_rct,
        A_rct,
        Y_rct,
        embed_dim,
        device,
        lambda_align=1.0,
        lr=1e-3,
        epochs=stage2_epochs,
        batch_size=128,
        seed=seed + 1000,
        align_mode="cond_mean",
        align_ref=align_ref,
    )

    notes = (
        "Spectral-product upper bound; ReLU and eval Dropout use constant 1; "
        "LayerNorm uses max|gamma|/sqrt(eps); residual block uses Lip(x+F(x)) <= 1 + Lip(F)."
    )
    rows = [
        _row(setting_name, "os_encoder_phi_o", phi_o, notes=notes),
        _row(setting_name, "rct_encoder_phi_r", phi_r, notes=notes),
        _row(setting_name, "outcome_head_treated", head_1, notes=notes),
        _row(setting_name, "outcome_head_control", head_0, notes=notes),
        _row(setting_name, "calibration_delta_treated", delta_1, notes=notes),
        _row(setting_name, "calibration_delta_control", delta_0, notes=notes),
    ]
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return rows


def main() -> None:
    out_dir = Path("results/lipschitz")
    out_dir.mkdir(parents=True, exist_ok=True)

    synthetic_settings = [
        (
            "synthetic_baseline_linear",
            dict(
                n_o=2500,
                n_r=500,
                p_z=30,
                p_u=10,
                p_v=20,
                d_true=5,
                sigma_v_sq=1.0,
                sigma_u_sq=0.5,
                outcome_type="linear",
                shift_magnitude=0.5,
                seed=20260601,
            ),
        ),
        (
            "synthetic_nonlinear_private_v",
            dict(
                n_o=2500,
                n_r=500,
                p_z=30,
                p_u=10,
                p_v=20,
                d_true=5,
                sigma_v_sq=0.1,
                sigma_u_sq=0.1,
                latent_dim=5,
                latent_scale_u=2.0,
                latent_scale_v=2.0,
                signal_weight_z=0.0,
                signal_weight_v=2.0,
                signal_weight_u=0.0,
                measurement_type="linear",
                outcome_type="tau_sin",
                tau_strength=2.0,
                tau_freq=1.5,
                shift_type="none",
                shift_magnitude=0.0,
                seed=20260602,
            ),
        ),
    ]

    rows: list[dict] = []
    for setting_name, cfg in synthetic_settings:
        os_data, rct_data, _, _ = generate_data(**cfg)
        rows.extend(_train_single_setting(setting_name, os_data, rct_data, seed=int(cfg["seed"])))

    rct_data, os_data, _ = load_calm_split(restrict_rct_to_ehr_sites=True, return_meta=True)
    rows.extend(_train_single_setting("gps_realdata_ehr_restricted", os_data, rct_data, seed=20260603))

    df = pd.DataFrame(rows)
    df["spectral_norm_regularization"] = "none"
    df["weight_decay"] = "Adam weight_decay=1e-4 in CALM-NN stage1/stage2 and CATE MLP helper; default CATE final model is Lasso."
    df["exact_lipschitz_note"] = "Exact ReLU-network Lipschitz constants are NP-hard; LipSDP-style tighter certification was not run."
    out = out_dir / "lipschitz_constants.csv"
    df.to_csv(out, index=False)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
