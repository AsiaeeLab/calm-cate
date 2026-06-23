from __future__ import annotations

import os
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

# Ensure local imports work when running from code/.
import sys

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.dgp import generate_data
from src.methods.htce import estimate_htce_dr, estimate_htce_t
from src.methods.mosaic_nn import estimate as estimate_mosaic_nn
from src.methods.racer import estimate as estimate_racer
from src.utils import evaluate_cate


@dataclass(frozen=True)
class MethodConfig:
    name: str
    method: str
    env: dict[str, str]
    kwargs: dict


def _set_env(overrides: dict[str, str]) -> dict[str, str | None]:
    prev = {}
    for k, v in overrides.items():
        prev[k] = os.environ.get(k)
        os.environ[k] = str(v)
    return prev


def _restore_env(prev: dict[str, str | None]) -> None:
    for k, v in prev.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v


def _run_one(method_cfg: MethodConfig, os_data: dict, rct_data: dict, tau_true: np.ndarray, seed: int) -> dict:
    prev = _set_env(method_cfg.env)
    try:
        t0 = time.perf_counter()
        if method_cfg.method == "RACER":
            tau_hat = estimate_racer(os_data, rct_data, n_folds=3, random_state=seed, **method_cfg.kwargs)
        elif method_cfg.method == "MOSAIC-NN":
            tau_hat = estimate_mosaic_nn(os_data, rct_data, n_folds=3, random_state=seed, **method_cfg.kwargs)
        elif method_cfg.method == "HTCE-T":
            tau_hat = estimate_htce_t(os_data, rct_data, n_folds=3, random_state=seed, **method_cfg.kwargs)
        elif method_cfg.method == "HTCE-DR":
            tau_hat = estimate_htce_dr(os_data, rct_data, n_folds=3, random_state=seed, **method_cfg.kwargs)
        else:  # pragma: no cover
            raise ValueError(f"Unknown method: {method_cfg.method}")
        sec = float(time.perf_counter() - t0)
        metrics = evaluate_cate(np.asarray(tau_hat, dtype=float), tau_true, seed=seed + 91, bootstrap_B=40)
        return {"rmse": metrics["rmse"], "bias": metrics["bias"], "method_seconds": sec, "error": ""}
    except Exception as e:
        return {"rmse": np.nan, "bias": np.nan, "method_seconds": np.nan, "error": repr(e)}
    finally:
        _restore_env(prev)


if __name__ == "__main__":
    # Tuning setup (small, fast).
    n_reps = int(os.environ.get("N_REPS", "5"))
    global_seed = int(os.environ.get("GLOBAL_SEED", "0"))

    # Hard regime: strong latent dependence + nonlinear τ(u,z).
    base_cfg = {
        "n_o": 10000,
        "n_r": 200,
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
        "outcome_type": "tau_sin",
        "tau_strength": 2.0,
        "tau_freq": 1.5,
        "shift_type": "none",
        "shift_magnitude": 0.0,
    }

    # Candidate configs (small grid).
    cfgs: list[MethodConfig] = [
        MethodConfig(
            name="RACER/default",
            method="RACER",
            env={},
            kwargs={},
        ),
        MethodConfig(
            name="MOSAIC-NN/single_lasso",
            method="MOSAIC-NN",
            env={
                "MOSAIC_NN_ARCH": "single",
                "MOSAIC_NN_ALIGN_MODE": "cond_mean",
                "MOSAIC_NN_HEAD": "linear",
                "MOSAIC_NN_CATE_MODEL": "lasso",
            },
            kwargs={"embed_dim": 8, "lambda_align": 1.0, "stage1_epochs": 100, "stage2_epochs": 60},
        ),
        MethodConfig(
            name="MOSAIC-NN/two_tower_mlp",
            method="MOSAIC-NN",
            env={
                "MOSAIC_NN_ARCH": "two_tower",
                "MOSAIC_NN_ALIGN_MODE": "none",
                "MOSAIC_NN_HEAD": "mlp",
                "MOSAIC_NN_CATE_MODEL": "mlp",
                "MOSAIC_NN_POST_CALIBRATE": "1",
            },
            kwargs={"embed_dim": 12, "lambda_align": 0.1, "stage1_epochs": 100, "stage2_epochs": 60},
        ),
        MethodConfig(
            name="MOSAIC-NN/two_tower_noalign_mlp",
            method="MOSAIC-NN",
            env={
                "MOSAIC_NN_ARCH": "two_tower",
                "MOSAIC_NN_ALIGN_MODE": "none",
                "MOSAIC_NN_HEAD": "mlp",
                "MOSAIC_NN_CATE_MODEL": "mlp",
                "MOSAIC_NN_POST_CALIBRATE": "0",
            },
            kwargs={"embed_dim": 12, "lambda_align": 0.0, "stage1_epochs": 100, "stage2_epochs": 60},
        ),
        MethodConfig(
            name="HTCE-T/default_scaled",
            method="HTCE-T",
            env={
                "HTCE_N_ITER": "2500",
                "HTCE_N_ITER_MIN": "150",
                "HTCE_PATIENCE": "15",
                "HTCE_LR": "3e-4",
                "HTCE_BATCH_SIZE": "256",
                "HTCE_NONLIN": "elu",
                "HTCE_PENALTY_DISC": "0.0",
            },
            kwargs={},
        ),
        MethodConfig(
            name="HTCE-T/disc_relu_big",
            method="HTCE-T",
            env={
                "HTCE_N_ITER": "3500",
                "HTCE_N_ITER_MIN": "200",
                "HTCE_PATIENCE": "20",
                "HTCE_LR": "2e-4",
                "HTCE_BATCH_SIZE": "256",
                "HTCE_NONLIN": "relu",
                "HTCE_UNITS_SHARED": "200",
                "HTCE_PENALTY_DISC": "1.0",
            },
            kwargs={},
        ),
        MethodConfig(
            name="HTCE-DR/default_scaled",
            method="HTCE-DR",
            env={
                "HTCE_N_ITER": "2500",
                "HTCE_N_ITER_MIN": "150",
                "HTCE_PATIENCE": "15",
                "HTCE_LR": "3e-4",
                "HTCE_LR_T": "3e-4",
                "HTCE_BATCH_SIZE": "256",
                "HTCE_NONLIN": "elu",
            },
            kwargs={},
        ),
        MethodConfig(
            name="HTCE-DR/relu_big",
            method="HTCE-DR",
            env={
                "HTCE_N_ITER": "3500",
                "HTCE_N_ITER_MIN": "200",
                "HTCE_PATIENCE": "20",
                "HTCE_LR": "2e-4",
                "HTCE_LR_T": "2e-4",
                "HTCE_BATCH_SIZE": "256",
                "HTCE_NONLIN": "relu",
                "HTCE_UNITS_OUT": "200",
                "HTCE_UNITS_OUT_T": "200",
            },
            kwargs={},
        ),
    ]

    rows = []
    for rep in range(1, n_reps + 1):
        seed = int(global_seed * 1_000_000 + 10_000 * rep + 123)
        os_data, rct_data, tau_true, _ = generate_data(seed=seed, **base_cfg)
        for cfg in cfgs:
            out = _run_one(cfg, os_data, rct_data, np.asarray(tau_true, dtype=float), seed=seed)
            rows.append(
                {
                    "replicate": rep,
                    "method": cfg.method,
                    "config": cfg.name,
                    **out,
                }
            )
        print(f"[{rep}/{n_reps}] completed")

    df = pd.DataFrame(rows)
    out_csv = ROOT / "results" / "csvs" / "tune_deep_tau_nonlinearity.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)

    summary = df.groupby(["method", "config"], as_index=False)["rmse"].mean().sort_values(["method", "rmse"])
    print(f"Saved {out_csv}")
    print(summary.to_string(index=False))

