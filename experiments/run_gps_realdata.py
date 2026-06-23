from __future__ import annotations

import multiprocessing as mp
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.datasets.gps import load_calm_split
from src.methods import METHODS
from src.utils import METHOD_COLORS, METHOD_ORDER


GPU_METHODS = {"CALM-NN", "HTCE-T", "HTCE-DR"}

RESULTS_ROOT = Path(
    os.environ.get("CALM_RESULTS_ROOT", str(ROOT / "results"))
)
TABLE_DIR = RESULTS_ROOT / "tables"
FIG_DIR = RESULTS_ROOT / "figures"
ANON_DIR = RESULTS_ROOT / "for_upload"

_GPS_RCT_DATA: dict | None = None
_GPS_OS_DATA: dict | None = None
_GPS_META: dict | None = None


@dataclass(frozen=True)
class GPSBootstrapTask:
    boot: int
    method: str
    strict: bool


def _env_int(*names: str, default: int) -> int:
    for name in names:
        val = os.environ.get(name)
        if val is not None and val.strip() != "":
            return int(val)
    return int(default)


def _selected_methods() -> list[str]:
    raw = os.environ.get("METHOD_FILTER", "").strip()
    if not raw:
        return list(METHOD_ORDER)
    aliases = {"MOSAIC-Lin": "CALM-Lin", "MOSAIC-NN": "CALM-NN"}
    requested = [aliases.get(m.strip(), m.strip()) for m in raw.split(",") if m.strip()]
    unknown = [m for m in requested if m not in METHOD_ORDER]
    if unknown:
        raise ValueError(f"Unknown METHOD_FILTER entries: {unknown}")
    return [m for m in METHOD_ORDER if m in set(requested)]


def _method_offset(method: str) -> int:
    return int(METHOD_ORDER.index(method))


def _init_gps_worker(rct_data: dict, os_data: dict, meta: dict) -> None:
    global _GPS_RCT_DATA, _GPS_OS_DATA, _GPS_META
    _GPS_RCT_DATA = rct_data
    _GPS_OS_DATA = os_data
    _GPS_META = meta


def _bootstrap_rct_data(rct_data: dict, idx: np.ndarray) -> dict:
    n = int(rct_data["Y"].shape[0])
    out = {}
    for key, value in rct_data.items():
        if key == "feature_names":
            out[key] = value
            continue
        arr = np.asarray(value)
        if arr.shape[:1] == (n,):
            out[key] = arr[idx]
        else:
            out[key] = value
    return out


def _run_bootstrap(task: GPSBootstrapTask) -> pd.DataFrame:
    if _GPS_RCT_DATA is None or _GPS_OS_DATA is None or _GPS_META is None:
        raise RuntimeError("GPS worker data were not initialized")
    rct_data = _GPS_RCT_DATA
    os_data = _GPS_OS_DATA
    meta = _GPS_META
    boot = int(task.boot)
    method = task.method
    strict = bool(task.strict)

    global_seed = int(os.environ.get("GLOBAL_SEED", "0"))
    boot_seed = int(global_seed * 1_000_000 + 20_000 + 1_000 * boot)
    method_seed = int(boot_seed + _method_offset(method))
    rng = np.random.default_rng(boot_seed)
    n_rct = int(rct_data["Y"].shape[0])
    idx = rng.choice(n_rct, size=n_rct, replace=True)
    boot_rct = _bootstrap_rct_data(rct_data, idx)

    start = time.perf_counter()
    try:
        tau_hat = METHODS[method](os_data, boot_rct, n_folds=5, random_state=method_seed)
        tau_hat = np.asarray(tau_hat, dtype=float).reshape(-1)
        if tau_hat.shape[0] != idx.shape[0] or not np.all(np.isfinite(tau_hat)):
            raise ValueError("Invalid tau_hat shape or values")
        d = pd.DataFrame({"original_idx": idx.astype(int), "tau_hat": tau_hat})
        d = d.groupby("original_idx", as_index=False)["tau_hat"].mean()
        d["method_failed"] = 0
        d["error"] = ""
    except Exception as e:
        if strict:
            raise
        d = pd.DataFrame({"original_idx": [-1], "tau_hat": [np.nan], "method_failed": [1], "error": [repr(e)]})

    d["analysis"] = "GPS"
    d["bootstrap"] = int(boot)
    d["method"] = method
    d["method_seconds"] = float(time.perf_counter() - start)
    d["n_rct"] = int(meta["rct_n"])
    d["n_ehr"] = int(meta["ehr_n"])
    return d[
        [
            "analysis",
            "bootstrap",
            "method",
            "original_idx",
            "tau_hat",
            "method_failed",
            "method_seconds",
            "error",
            "n_rct",
            "n_ehr",
        ]
    ]


def _checkpoint_raw(frames: list[pd.DataFrame], raw_path: Path) -> None:
    raw = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    raw.to_csv(raw_path, index=False)


def evaluate_ci_width(preds: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for method, d_method in preds[preds["method_failed"].eq(0)].groupby("method"):
        unit_stats = []
        for original_idx, d_unit in d_method.groupby("original_idx"):
            vals = d_unit["tau_hat"].to_numpy(dtype=float)
            vals = vals[np.isfinite(vals)]
            if vals.shape[0] < 2:
                continue
            lo, hi = np.percentile(vals, [2.5, 97.5])
            width = float(hi - lo)
            unit_stats.append((int(original_idx), width, 0.25 * width**2, int(vals.shape[0])))

        if not unit_stats:
            rows.append(
                {
                    "method": method,
                    "mean_ci_width": np.nan,
                    "ci_width_se": np.nan,
                    "mean_radius": np.nan,
                    "radius_se": np.nan,
                    "n_replicates": 0,
                    "n_units_with_ci": 0,
                }
            )
            continue

        unit_df = pd.DataFrame(unit_stats, columns=["original_idx", "ci_width", "radius", "n_unit_replicates"])
        widths = unit_df["ci_width"].to_numpy(dtype=float)
        radii = unit_df["radius"].to_numpy(dtype=float)
        rows.append(
            {
                "method": method,
                "mean_ci_width": float(np.mean(widths)),
                "ci_width_se": float(np.std(widths, ddof=1) / np.sqrt(max(widths.shape[0], 1))),
                "mean_radius": float(np.mean(radii)),
                "radius_se": float(np.std(radii, ddof=1) / np.sqrt(max(radii.shape[0], 1))),
                "n_replicates": int(d_method["bootstrap"].nunique()),
                "n_units_with_ci": int(unit_df.shape[0]),
            }
        )

    out = pd.DataFrame(rows)
    if out.empty:
        return out
    racer = out.loc[out["method"].eq("RACER"), "mean_ci_width"]
    racer_width = float(racer.iloc[0]) if not racer.empty else np.nan
    out["rel_reduction_vs_RACER"] = (racer_width - out["mean_ci_width"]) / racer_width
    out = out.set_index("method").reindex([m for m in METHOD_ORDER if m in set(out["method"])]).reset_index()
    return out[
        [
            "method",
            "mean_ci_width",
            "ci_width_se",
            "mean_radius",
            "radius_se",
            "rel_reduction_vs_RACER",
            "n_replicates",
            "n_units_with_ci",
        ]
    ]


def _plot(summary: pd.DataFrame) -> Path:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    ANON_DIR.mkdir(parents=True, exist_ok=True)

    summary = summary.dropna(subset=["mean_ci_width"]).copy()
    summary = summary.set_index("method").reindex([m for m in METHOD_ORDER if m in set(summary["method"])]).reset_index()

    fig, ax = plt.subplots(figsize=(8.0, 4.4))
    x = np.arange(summary.shape[0])
    colors = [METHOD_COLORS.get(m, "gray") for m in summary["method"]]
    ax.bar(x, summary["mean_ci_width"], color=colors, alpha=0.9)
    ax.errorbar(
        x,
        summary["mean_ci_width"],
        yerr=np.nan_to_num(summary["ci_width_se"].to_numpy(dtype=float), nan=0.0),
        fmt="none",
        ecolor="black",
        elinewidth=1.0,
        capsize=3,
    )
    ax.set_xticks(x)
    ax.set_xticklabels(summary["method"], rotation=30, ha="right")
    ax.set_ylabel("Mean 95% CI width")
    ax.set_xlabel("Method")
    ax.set_title("GPS + EHR")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()

    out = FIG_DIR / "fig_realdata_gps.pdf"
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig_realdata_gps.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    shutil.copy2(out, ANON_DIR / out.name)
    return out


if __name__ == "__main__":
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    ANON_DIR.mkdir(parents=True, exist_ok=True)

    boot_B = _env_int("BOOT_B", "GPS_BOOT_B", "N_REPS", default=200)
    n_jobs = _env_int("N_JOBS", default=1)
    methods = _selected_methods()
    strict = os.environ.get("STRICT_METHODS", "0").strip().lower() in ("1", "true", "yes")

    rct_data, os_data, meta = load_calm_split(restrict_rct_to_ehr_sites=True, return_meta=True)
    _init_gps_worker(rct_data, os_data, meta)
    raw_path = TABLE_DIR / "realdata_gps_replicates.csv"
    summary_path = TABLE_DIR / "realdata_gps.csv"

    existing = pd.read_csv(raw_path) if raw_path.exists() else pd.DataFrame()
    if not existing.empty:
        existing = existing.drop_duplicates(["bootstrap", "method", "original_idx"], keep="last").copy()
    done = set()
    if not existing.empty:
        done = set(zip(existing["bootstrap"].astype(int), existing["method"].astype(str)))

    all_tasks = [
        GPSBootstrapTask(boot=int(boot), method=method, strict=strict)
        for boot in range(1, boot_B + 1)
        for method in methods
    ]
    pending_tasks = [task for task in all_tasks if (task.boot, task.method) not in done]
    cpu_tasks = [task for task in pending_tasks if task.method not in GPU_METHODS]
    gpu_tasks = [task for task in pending_tasks if task.method in GPU_METHODS]

    frames = [] if existing.empty else [existing]
    t0 = time.perf_counter()
    total = len(all_tasks)
    counter = total - len(pending_tasks)
    checkpoint_every = _env_int("CHECKPOINT_EVERY", default=10)
    print(
        f"[GPS] {len(cpu_tasks)} CPU and {len(gpu_tasks)} GPU fits pending "
        f"({counter}/{total} already complete, N_JOBS={n_jobs})"
    )

    if cpu_tasks and n_jobs > 1:
        mp_ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(
            max_workers=n_jobs,
            mp_context=mp_ctx,
            initializer=_init_gps_worker,
            initargs=(rct_data, os_data, meta),
        ) as ex:
            futures = {ex.submit(_run_bootstrap, task): task for task in cpu_tasks}
            for fut in as_completed(futures):
                frames.append(fut.result())
                counter += 1
                if checkpoint_every > 0 and counter % checkpoint_every == 0:
                    _checkpoint_raw(frames, raw_path)
                    elapsed = (time.perf_counter() - t0) / 60.0
                    print(f"[GPS CPU] {counter}/{total} bootstrap-method fits complete ({elapsed:.1f} min)")
    else:
        for task in cpu_tasks:
            frames.append(_run_bootstrap(task))
            counter += 1
            if checkpoint_every > 0 and counter % checkpoint_every == 0:
                _checkpoint_raw(frames, raw_path)
                elapsed = (time.perf_counter() - t0) / 60.0
                print(f"[GPS CPU] {counter}/{total} bootstrap-method fits complete ({elapsed:.1f} min)")

    for task in gpu_tasks:
        frames.append(_run_bootstrap(task))
        counter += 1
        if checkpoint_every > 0 and counter % checkpoint_every == 0:
            _checkpoint_raw(frames, raw_path)
            elapsed = (time.perf_counter() - t0) / 60.0
            print(f"[GPS GPU] {counter}/{total} bootstrap-method fits complete ({elapsed:.1f} min)")

    raw = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    raw.to_csv(raw_path, index=False)
    summary = evaluate_ci_width(raw)
    summary.to_csv(summary_path, index=False)
    fig_path = _plot(summary)
    print(f"Saved {summary_path}")
    print(f"Saved {fig_path}")
