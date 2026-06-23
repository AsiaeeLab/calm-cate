"""Shared helpers for simulation experiment scripts."""

from __future__ import annotations

import os
import sys
import time
import json
import hashlib
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

# Ensure local package imports work when running from code/.
ROOT = Path(__file__).resolve().parents[1]
SRC_PARENT = ROOT
if str(SRC_PARENT) not in sys.path:
    sys.path.insert(0, str(SRC_PARENT))

from src.dgp import generate_data
from src.methods import METHODS
from src.utils import METHOD_ORDER, check_finite, evaluate_cate


@dataclass(frozen=True)
class ExperimentTask:
    setting_name: str
    setting_value: object
    replicate: int
    base_config: dict


def _stable_hash_int(text: str, *, digest_size: int = 4) -> int:
    digest = hashlib.blake2b(text.encode("utf-8"), digest_size=digest_size).digest()
    return int.from_bytes(digest, byteorder="little", signed=False)


def _resolve_config(task: ExperimentTask) -> tuple[dict, dict]:
    cfg = dict(task.base_config)
    meta = {}

    if isinstance(task.setting_value, dict):
        for key, value in task.setting_value.items():
            if str(key).startswith("_"):
                meta[str(key).lstrip("_")] = value
            else:
                cfg[key] = value
                meta[key] = value
    elif task.setting_name == "shared_proportion":
        p_z, p_v = task.setting_value
        cfg["p_z"] = int(p_z)
        cfg["p_v"] = int(p_v)
        meta["shared_proportion"] = float(p_z / (p_z + p_v))
    else:
        cfg[task.setting_name] = task.setting_value
        meta[task.setting_name] = task.setting_value

    return cfg, meta


def _selected_method_order() -> list[str]:
    raw = os.environ.get("METHOD_FILTER", "").strip()
    if not raw:
        return list(METHOD_ORDER)

    aliases = {
        "MOSAIC-Lin": "CALM-Lin",
        "MOSAIC-NN": "CALM-NN",
    }
    requested = [aliases.get(m.strip(), m.strip()) for m in raw.split(",") if m.strip()]
    unknown = [m for m in requested if m not in METHOD_ORDER]
    if unknown:
        raise ValueError(f"Unknown METHOD_FILTER entries: {unknown}; valid methods are {METHOD_ORDER}")
    return [m for m in METHOD_ORDER if m in set(requested)]


def _run_all_methods(os_data, rct_data, seed: int, n_folds: int, diag_context: dict | None = None):
    outputs: dict[str, np.ndarray] = {}
    failures: dict[str, int] = {}
    errors: dict[str, str] = {}
    runtimes: dict[str, float] = {}

    strict = os.environ.get("STRICT_METHODS", "0").strip().lower() in ("1", "true", "yes")
    n_rct = int(rct_data["Y"].shape[0])

    old_context = os.environ.get("CALM_DIAG_CONTEXT")
    if diag_context is not None:
        os.environ["CALM_DIAG_CONTEXT"] = json.dumps(diag_context, default=str)

    try:
        for method in _selected_method_order():
            rs = seed
            t0 = time.perf_counter()
            old_method = os.environ.get("CALM_DIAG_METHOD")
            os.environ["CALM_DIAG_METHOD"] = method
            try:
                tau_hat = METHODS[method](os_data, rct_data, n_folds=n_folds, random_state=rs)
                tau_hat = np.asarray(tau_hat, dtype=float)
                if tau_hat.shape[0] != rct_data["Y"].shape[0] or not np.all(np.isfinite(tau_hat)):
                    raise ValueError("Invalid tau_hat output")
                outputs[method] = tau_hat
                failures[method] = 0
                errors[method] = ""
            except Exception as e:
                if strict:
                    raise
                outputs[method] = np.full(n_rct, np.nan, dtype=float)
                failures[method] = 1
                errors[method] = repr(e)
            finally:
                runtimes[method] = float(time.perf_counter() - t0)
                if old_method is None:
                    os.environ.pop("CALM_DIAG_METHOD", None)
                else:
                    os.environ["CALM_DIAG_METHOD"] = old_method
    finally:
        if old_context is None:
            os.environ.pop("CALM_DIAG_CONTEXT", None)
        else:
            os.environ["CALM_DIAG_CONTEXT"] = old_context

    return outputs, failures, errors, runtimes


def _run_one_task(task: ExperimentTask):
    cfg, meta = _resolve_config(task)
    global_seed = int(os.environ.get("GLOBAL_SEED", "0"))
    setting_key = f"{task.setting_name}={task.setting_value}"
    setting_hash = _stable_hash_int(setting_key) % 10_000
    seed = int(global_seed * 1_000_000 + 10_000 * task.replicate + setting_hash)

    os_data, rct_data, tau_true, dgp_meta = generate_data(seed=seed, **cfg)

    diagnostics = _compute_diagnostics(os_data=os_data, rct_data=rct_data, tau_true=tau_true, seed=seed + 17)
    if isinstance(dgp_meta, dict):
        diagnostics["tau_true_mode"] = str(dgp_meta.get("tau_true_mode", "")).strip()
        diagnostics["oracle_tau_r2"] = float(dgp_meta.get("oracle_tau_r2", np.nan))
    diag_context = {
        "seed": seed,
        "replicate": task.replicate,
        "setting_name": task.setting_name,
        **meta,
    }
    if isinstance(dgp_meta, dict):
        for key in ("signal_routing", "signal_weight_z", "signal_weight_v", "signal_weight_u", "tau_true_mode"):
            if key in dgp_meta:
                diag_context[key] = dgp_meta[key]

    method_preds, failures, errors, runtimes = _run_all_methods(
        os_data,
        rct_data,
        seed=seed,
        n_folds=5,
        diag_context=diag_context,
    )

    rows = []
    for method in method_preds:
        metrics = evaluate_cate(method_preds[method], tau_true, seed=seed + 91, bootstrap_B=40)
        row = {
            "replicate": task.replicate,
            "method": method,
            "method_failed": failures.get(method, 0),
            "error": errors.get(method, ""),
            "method_seconds": runtimes.get(method, np.nan),
            **meta,
            **diagnostics,
            **metrics,
        }
        rows.append(row)
    return rows


def _ridge_predict(X: np.ndarray, Y: np.ndarray, X_pred: np.ndarray, *, alpha: float = 1.0) -> np.ndarray:
    X = np.asarray(X, dtype=float)
    Y = np.asarray(Y, dtype=float)
    X_pred = np.asarray(X_pred, dtype=float)
    if X.shape[0] < 3:
        return np.full((X_pred.shape[0],) + Y.shape[1:], float(np.mean(Y)), dtype=float)

    mean = np.mean(X, axis=0, keepdims=True)
    std = np.std(X, axis=0, keepdims=True)
    std = np.where(std < 1e-8, 1.0, std)
    Xs = (X - mean) / std
    Xps = (X_pred - mean) / std
    Xs = np.hstack([np.ones((Xs.shape[0], 1)), Xs])
    Xps = np.hstack([np.ones((Xps.shape[0], 1)), Xps])

    alpha = float(max(alpha, 1e-12))
    XtX = Xs.T @ Xs + alpha * np.eye(Xs.shape[1])
    XtY = Xs.T @ Y
    W = np.linalg.solve(XtX, XtY)
    return Xps @ W


def _r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    sse = float(np.mean((y_true - y_pred) ** 2))
    sst = float(np.mean((y_true - np.mean(y_true, axis=0, keepdims=True)) ** 2))
    if sst <= 1e-12:
        return 0.0
    return 1.0 - sse / sst


def _compute_diagnostics(*, os_data: dict, rct_data: dict, tau_true: np.ndarray, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    Z_r = np.asarray(rct_data["Z"], dtype=float)
    U_r = np.asarray(rct_data["U"], dtype=float)
    V_r = np.asarray(rct_data.get("V_hidden"), dtype=float)
    tau_true = np.asarray(tau_true, dtype=float).reshape(-1)

    alpha = float(os.environ.get("DIAG_RIDGE_ALPHA", "1.0"))

    # R^2 of V ~ Z and V ~ (U,Z) on the RCT sample (uses V_hidden).
    vz_hat = _ridge_predict(Z_r, V_r, Z_r, alpha=alpha)
    r2_v_on_z = _r2(V_r, vz_hat)
    uz = np.hstack([U_r, Z_r]) if U_r.size and Z_r.size else (U_r if Z_r.size == 0 else Z_r)
    vuz_hat = _ridge_predict(uz, V_r, uz, alpha=alpha)
    r2_v_on_uz = _r2(V_r, vuz_hat)

    # Partial correlation proxy: corr(U_res, V_res) after residualizing both on Z.
    u_hat = _ridge_predict(Z_r, U_r, Z_r, alpha=alpha)
    v_hat = vz_hat
    u_res = U_r - u_hat
    v_res = V_r - v_hat
    u_res = u_res - np.mean(u_res, axis=0, keepdims=True)
    v_res = v_res - np.mean(v_res, axis=0, keepdims=True)
    std_u = np.sqrt(np.mean(u_res**2, axis=0, keepdims=True)) + 1e-8
    std_v = np.sqrt(np.mean(v_res**2, axis=0, keepdims=True)) + 1e-8
    corr = (u_res.T @ v_res) / float(u_res.shape[0])
    corr = corr / (std_u.T @ std_v)
    pcorr_uv_given_z = float(np.mean(np.abs(corr)))

    # Does τ depend on U beyond Z?
    tau_z_hat = _ridge_predict(Z_r, tau_true, Z_r, alpha=alpha).reshape(-1)
    r2_tau_on_z = _r2(tau_true, tau_z_hat)
    tau_uz_hat = _ridge_predict(uz, tau_true, uz, alpha=alpha).reshape(-1)
    r2_tau_on_uz = _r2(tau_true, tau_uz_hat)

    # Simple OS-side imputation difficulty as well.
    Z_o = np.asarray(os_data["Z"], dtype=float)
    V_o = np.asarray(os_data["V"], dtype=float)
    vo_hat = _ridge_predict(Z_o, V_o, Z_o, alpha=alpha)
    r2_v_on_z_os = _r2(V_o, vo_hat)

    diag = {
        "r2_v_on_z": float(r2_v_on_z),
        "r2_v_on_uz": float(r2_v_on_uz),
        "delta_r2_v_u_given_z": float(r2_v_on_uz - r2_v_on_z),
        "pcorr_uv_given_z": float(pcorr_uv_given_z),
        "r2_tau_on_z": float(r2_tau_on_z),
        "r2_tau_on_uz": float(r2_tau_on_uz),
        "delta_r2_tau_u_given_z": float(r2_tau_on_uz - r2_tau_on_z),
        "r2_v_on_z_os": float(r2_v_on_z_os),
        # Noise-injection sanity: random-feature seed used for diagnostics (helps reproduce issues).
        "diag_seed": int(rng.integers(0, 1_000_000)),
    }
    return diag


def run_experiment(
    *,
    setting_name: str,
    setting_values: list,
    base_config: dict,
    output_csv: Path,
    expected_rows: int,
    n_replicates: int = 100,
):
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    tasks = [
        ExperimentTask(setting_name=setting_name, setting_value=val, replicate=rep, base_config=base_config)
        for val in setting_values
        for rep in range(1, n_replicates + 1)
    ]

    n_jobs = int(os.environ.get("N_JOBS", "1"))
    checkpoint_every = int(os.environ.get("CHECKPOINT_EVERY", "50"))
    start = time.time()

    all_rows = []

    def _build_df(rows: list) -> pd.DataFrame:
        df = pd.DataFrame(rows)

        # Column ordering
        metric_cols = ["rmse", "bias", "coverage_95"]
        if tasks and isinstance(tasks[0].setting_value, dict):
            setting_cols = [str(k).lstrip("_") for k in tasks[0].setting_value.keys()]
        else:
            setting_cols = [setting_name]
        ordered = ["replicate", *setting_cols, "method", "method_failed", *metric_cols, "method_seconds", "error"]
        if setting_name == "shared_proportion":
            ordered = ["replicate", "shared_proportion", "method", "method_failed", *metric_cols, "method_seconds", "error"]
        # Be robust to missing columns during partial writes.
        for col in ordered:
            if col not in df.columns:
                df[col] = np.nan
        extra = sorted([c for c in df.columns if c not in ordered])
        return df[ordered + extra]

    partial_csv = output_csv.with_suffix(".partial.csv")

    def _checkpoint(idx: int) -> None:
        if checkpoint_every <= 0 or idx % checkpoint_every != 0:
            return
        try:
            _build_df(all_rows).to_csv(partial_csv, index=False)
            elapsed = time.time() - start
            print(f"[checkpoint] wrote {partial_csv.name} at {idx}/{len(tasks)} tasks ({elapsed/60:.2f} min)")
        except Exception as e:  # pragma: no cover
            print(f"[checkpoint] failed: {e!r}")

    if n_jobs <= 1:
        for idx, task in enumerate(tasks, start=1):
            all_rows.extend(_run_one_task(task))
            if idx % 10 == 0:
                print(f"[{idx}/{len(tasks)}] completed")
            _checkpoint(idx)
    else:
        # Use `spawn` so CUDA can be used safely inside worker processes.
        with ProcessPoolExecutor(max_workers=n_jobs, mp_context=mp.get_context("spawn")) as ex:
            futs = [ex.submit(_run_one_task, task) for task in tasks]
            for idx, fut in enumerate(as_completed(futs), start=1):
                all_rows.extend(fut.result())
                if idx % 10 == 0:
                    print(f"[{idx}/{len(tasks)}] completed")
                _checkpoint(idx)

    df = _build_df(all_rows)

    df_ok = df[df["method_failed"] == 0] if "method_failed" in df.columns else df
    metric_cols = ["rmse", "bias", "coverage_95"]
    check_finite(df_ok, metric_cols)

    if df.shape[0] != expected_rows:
        raise ValueError(f"Unexpected row count for {output_csv.name}: {df.shape[0]} != {expected_rows}")

    df.to_csv(output_csv, index=False)
    if partial_csv.exists():  # pragma: no cover
        partial_csv.unlink()
    elapsed = time.time() - start
    print(f"Saved {output_csv} with {df.shape[0]} rows in {elapsed / 60:.2f} min")
    return df
