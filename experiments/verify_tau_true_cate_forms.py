from __future__ import annotations

import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.dgp import generate_data


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=float).reshape(-1)
    b = np.asarray(b, dtype=float).reshape(-1)
    if a.size != b.size:
        raise ValueError("Shape mismatch")
    if a.size < 3:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


if __name__ == "__main__":
    # Configure a stronger oracle for the verification check.
    # Use the torch MLP oracle by default; it is substantially more accurate than
    # the RFF ridge approximation for the nonlinear forms below.
    os.environ.setdefault("TAU_TRUE_ORACLE_MODEL", "mlp")
    os.environ.setdefault("TAU_TRUE_MC_SAMPLES", "50000")
    os.environ.setdefault("TAU_TRUE_MLP_EPOCHS", "150")
    os.environ.setdefault("TAU_TRUE_MLP_PATIENCE", "15")
    os.environ.setdefault("TAU_TRUE_MLP_HIDDEN1", "256")
    os.environ.setdefault("TAU_TRUE_MLP_HIDDEN2", "128")
    os.environ.setdefault("TAU_TRUE_MLP_LR", "1e-3")
    os.environ.setdefault("TAU_TRUE_MLP_WEIGHT_DECAY", "1e-4")
    os.environ.setdefault("MOSAIC_DEVICE", "cpu")

    base_cfg = {
        "n_o": 10000,
        "n_r": 500,
        "p_z": 30,
        "p_u": 10,
        "p_v": 20,
        "d_true": 5,
        "sigma_v_sq": 0.1,
        "sigma_u_sq": 0.1,
        "latent_dim": 5,
        "latent_scale_u": 2.0,
        "latent_scale_v": 2.0,
        "signal_weight_z": 0.0,
        "signal_weight_v": 2.0,
        "signal_weight_u": 0.0,
        "measurement_type": "linear",
        "tau_strength": 2.0,
        "tau_freq": 1.5,
        "shift_type": "none",
        "shift_magnitude": 0.0,
    }

    seed = int(os.environ.get("SEED", "123"))

    for outcome_type in ["tau_quad", "tau_abs"]:
        _, _, tau_a, _ = generate_data(seed=seed, outcome_type=outcome_type, tau_true_mode="analytic", **base_cfg)
        _, _, tau_o, meta_o = generate_data(seed=seed, outcome_type=outcome_type, tau_true_mode="oracle", **base_cfg)
        c = _corr(tau_a, tau_o)
        r2 = float(meta_o.get("oracle_tau_r2", np.nan)) if isinstance(meta_o, dict) else float("nan")
        print(f"{outcome_type}: corr(analytic, oracle)={c:.4f}  oracle_r2_in={r2:.4f}")
        if not np.isfinite(c) or c < 0.99:
            raise SystemExit(f"FAILED: correlation < 0.99 for {outcome_type} (got {c})")

    print("PASS: analytic vs oracle tau_true agreement looks good.")
