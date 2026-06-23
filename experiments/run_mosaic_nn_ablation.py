"""Ablations for MOSAIC-NN (alignment strength, embed dim, epochs).

This is intended for appendix/runtime-sensitivity reporting, not the main grids.

Run (example):
  N_REPS=20 N_JOBS=2 MOSAIC_DEVICE=cuda python3 -u code/experiments/run_mosaic_nn_ablation.py
"""

from __future__ import annotations

import os
import sys
import time
import hashlib
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.dgp import generate_data  # noqa: E402
from src.methods.mosaic_nn import estimate as estimate_mosaic_nn  # noqa: E402
from src.methods.mosaic_linear import estimate as estimate_mosaic_lin  # noqa: E402
from src.methods.racer import estimate as estimate_racer  # noqa: E402
from src.utils import evaluate_cate  # noqa: E402


@dataclass(frozen=True)
class AblationTask:
    embed_dim: int
    lambda_align: float
    stage2_epochs: int
    replicate: int


def _stable_hash_int(text: str, *, digest_size: int = 4) -> int:
    digest = hashlib.blake2b(text.encode("utf-8"), digest_size=digest_size).digest()
    return int.from_bytes(digest, byteorder="little", signed=False)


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


def _env_str(name: str, default: str) -> str:
    val = os.environ.get(name)
    if val is None or val.strip() == "":
        return str(default)
    return str(val)


def _parse_list(text: str, *, cast):
    items = []
    for part in str(text).split(","):
        part = part.strip()
        if not part:
            continue
        items.append(cast(part))
    return items


def _run_one(task: AblationTask, *, base_seed: int, base_config: dict):
    # Keep the underlying dataset fixed across hyperparameter configs so RMSE
    # differences reflect the config rather than DGP randomness.
    base_key = repr(sorted(base_config.items()))
    base_hash = _stable_hash_int(base_key) % 10_000
    seed = int(base_seed + 10_000 * task.replicate + base_hash)

    os_data, rct_data, tau_true, _ = generate_data(seed=seed, **base_config)

    align_mode = _env_str("MOSAIC_NN_ALIGN_MODE", "cond_mean")
    encoder_type = _env_str("MOSAIC_NN_ENCODER", "resmlp_ln")
    dropout = float(_env_float("MOSAIC_NN_DROPOUT", 0.0))

    rows = []
    for method, fn in [
        ("RACER", estimate_racer),
        ("MOSAIC-Lin", estimate_mosaic_lin),
        ("MOSAIC-NN", lambda o, r: estimate_mosaic_nn(  # type: ignore[misc]
            o,
            r,
            n_folds=5,
            random_state=seed,
            embed_dim=task.embed_dim,
            lambda_align=task.lambda_align,
            stage2_epochs=task.stage2_epochs,
        )),
    ]:
        t0 = time.perf_counter()
        tau_hat = fn(os_data, rct_data, n_folds=5, random_state=seed) if method != "MOSAIC-NN" else fn(os_data, rct_data)  # type: ignore[arg-type]
        elapsed = float(time.perf_counter() - t0)
        metrics = evaluate_cate(np.asarray(tau_hat, dtype=float), tau_true, seed=seed + 91, bootstrap_B=40)
        rows.append(
            {
                "replicate": task.replicate,
                "method": method,
                "align_mode": align_mode,
                "encoder": encoder_type,
                "dropout": dropout,
                "embed_dim": task.embed_dim,
                "lambda_align": task.lambda_align,
                "stage2_epochs": task.stage2_epochs,
                "method_seconds": elapsed,
                **metrics,
            }
        )
    return rows


def main() -> None:
    n_reps = int(os.environ.get("N_REPS", "20"))
    n_jobs = int(os.environ.get("N_JOBS", "2"))
    global_seed = int(os.environ.get("GLOBAL_SEED", "0"))
    base_seed = global_seed * 1_000_000 + 77

    tag = os.environ.get("ABL_TAG", "").strip()
    suffix = f"_{tag}" if tag else ""
    out_csv = ROOT / "results" / "csvs" / f"mosaic_nn_ablation{suffix}.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    base_config = {
        "n_o": _env_int("ABL_N_O", 10000),
        "n_r": _env_int("ABL_N_R", 500),
        "p_z": _env_int("ABL_P_Z", 30),
        "p_u": _env_int("ABL_P_U", 10),
        "p_v": _env_int("ABL_P_V", 20),
        "d_true": _env_int("ABL_D_TRUE", 5),
        "sigma_v_sq": _env_float("ABL_SIGMA_V_SQ", 1.0),
        "sigma_u_sq": _env_float("ABL_SIGMA_U_SQ", 0.5),
        "outcome_type": _env_str("ABL_OUTCOME_TYPE", "linear"),
        "shift_magnitude": _env_float("ABL_SHIFT", 0.5),
    }

    embed_dims = _parse_list(_env_str("ABL_EMBED_DIMS", "5,8,12"), cast=int)
    lambdas = _parse_list(_env_str("ABL_LAMBDAS", "0.0,0.5,1.0,2.0"), cast=float)
    stage2_epochs_list = _parse_list(_env_str("ABL_STAGE2_EPOCHS", "30,60"), cast=int)

    tasks = [
        AblationTask(embed_dim=d, lambda_align=lam, stage2_epochs=e2, replicate=rep)
        for rep in range(1, n_reps + 1)
        for d in embed_dims
        for lam in lambdas
        for e2 in stage2_epochs_list
    ]

    start = time.time()
    all_rows = []
    if n_jobs <= 1:
        for t in tasks:
            all_rows.extend(_run_one(t, base_seed=base_seed, base_config=base_config))
    else:
        with ProcessPoolExecutor(max_workers=n_jobs, mp_context=mp.get_context("spawn")) as ex:
            futs = [ex.submit(_run_one, t, base_seed=base_seed, base_config=base_config) for t in tasks]
            for idx, fut in enumerate(as_completed(futs), start=1):
                all_rows.extend(fut.result())
                if idx % 10 == 0:
                    print(f"[{idx}/{len(tasks)}] completed")

    df = pd.DataFrame(all_rows)
    df.to_csv(out_csv, index=False)
    elapsed = time.time() - start
    print(f"Saved {out_csv} with {df.shape[0]} rows in {elapsed/60:.2f} min")


if __name__ == "__main__":
    main()
