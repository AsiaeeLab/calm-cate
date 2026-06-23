"""Semi-synthetic benchmark using IHDP covariates (econml-bundled).

Run:
  python3 code/experiments/run_ihdp_benchmark.py

Env knobs:
  - `IHDP_N_REPS` (default: 50)
  - `IHDP_N_O` (default: 5000)
  - `IHDP_N_R` (default: 2000)
  - `IHDP_SHIFT` (default: 0.5)
  - `IHDP_NOISE_STD` (default: 1.0)
  - `GLOBAL_SEED` (default: 0)
  - `N_JOBS` (default: 2)
  - `STRICT_METHODS=1` to fail fast on method errors
"""

from __future__ import annotations

import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import multiprocessing as mp

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.datasets.ihdp import generate_ihdp_domains  # noqa: E402
from src.methods import METHODS  # noqa: E402
from src.utils import METHOD_ORDER, evaluate_cate  # noqa: E402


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


def _run_one(rep: int, *, base_seed: int, n_o: int, n_r: int, shift: float, noise_std: float, strict: bool):
    seed = int(base_seed + rep)
    os_data, rct_data, tau_true, _ = generate_ihdp_domains(
        n_o=n_o,
        n_r=n_r,
        shift_magnitude=shift,
        noise_std=noise_std,
        seed=seed,
    )

    rows = []
    for method in METHOD_ORDER:
        failed = 0
        t0 = time.perf_counter()
        try:
            tau_hat = METHODS[method](os_data, rct_data, n_folds=5, random_state=seed)
            tau_hat = np.asarray(tau_hat, dtype=float)
            if tau_hat.shape != tau_true.shape or not np.all(np.isfinite(tau_hat)):
                raise ValueError("Invalid tau_hat")
            metrics = evaluate_cate(tau_hat, tau_true, seed=seed + 91, bootstrap_B=40)
        except Exception as e:
            if strict:
                raise
            failed = 1
            metrics = {"rmse": np.nan, "bias": np.nan, "coverage_95": np.nan}
            metrics["error"] = repr(e)

        row = {
            "replicate": rep,
            "method": method,
            "n_o": n_o,
            "n_r": n_r,
            "shift_magnitude": shift,
            "noise_std": noise_std,
            "method_failed": failed,
            "method_seconds": float(time.perf_counter() - t0),
            **metrics,
        }
        rows.append(row)
    return rows


def main() -> None:
    out_csv = ROOT / "results" / "csvs" / "ihdp_benchmark.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    n_reps = _env_int("IHDP_N_REPS", 50)
    n_o = _env_int("IHDP_N_O", 5000)
    n_r = _env_int("IHDP_N_R", 2000)
    shift = _env_float("IHDP_SHIFT", 0.5)
    noise_std = _env_float("IHDP_NOISE_STD", 1.0)
    base_seed = _env_int("GLOBAL_SEED", 0) * 10_000 + 123

    strict = os.environ.get("STRICT_METHODS", "0").strip().lower() in ("1", "true", "yes")
    n_jobs = _env_int("N_JOBS", 2)

    start = time.time()
    all_rows = []
    reps = list(range(1, n_reps + 1))

    if n_jobs <= 1:
        for rep in reps:
            all_rows.extend(
                _run_one(
                    rep,
                    base_seed=base_seed,
                    n_o=n_o,
                    n_r=n_r,
                    shift=shift,
                    noise_std=noise_std,
                    strict=strict,
                )
            )
            if rep % 5 == 0:
                print(f"[{rep}/{n_reps}] completed")
    else:
        # Use `spawn` so CUDA can be used safely inside worker processes.
        with ProcessPoolExecutor(max_workers=n_jobs, mp_context=mp.get_context("spawn")) as ex:
            futs = [
                ex.submit(
                    _run_one,
                    rep,
                    base_seed=base_seed,
                    n_o=n_o,
                    n_r=n_r,
                    shift=shift,
                    noise_std=noise_std,
                    strict=strict,
                )
                for rep in reps
            ]
            for idx, fut in enumerate(as_completed(futs), start=1):
                all_rows.extend(fut.result())
                if idx % 5 == 0:
                    print(f"[{idx}/{n_reps}] completed")

    df = pd.DataFrame(all_rows)
    df.to_csv(out_csv, index=False)
    elapsed = time.time() - start
    print(f"Saved {out_csv} with {df.shape[0]} rows in {elapsed/60:.2f} min")


if __name__ == "__main__":
    main()
