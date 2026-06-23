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

from src.datasets.star import load_calm_split
from src.methods import METHODS
from src.utils import METHOD_COLORS, METHOD_ORDER, evaluate_cate


GPU_METHODS = {"CALM-NN", "HTCE-T", "HTCE-DR"}

RESULTS_ROOT = Path(
    os.environ.get("CALM_RESULTS_ROOT", str(ROOT / "results"))
)
TABLE_DIR = RESULTS_ROOT / "tables"
FIG_DIR = RESULTS_ROOT / "figures"
ANON_DIR = RESULTS_ROOT / "for_upload"


@dataclass(frozen=True)
class StarTask:
    q: float
    rep: int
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


def _run_one(task: StarTask) -> dict:
    q = float(task.q)
    rep = int(task.rep)
    method = task.method
    strict = bool(task.strict)

    split_seed = int(os.environ.get("GLOBAL_SEED", "0")) * 1_000_000 + 10_000 * rep + int(round(1000 * q))
    method_seed = int(split_seed + _method_offset(method))
    rct_data, os_data, meta = load_calm_split(q=q, seed=split_seed, return_meta=True)
    tau_true = np.asarray(rct_data["tau_true"], dtype=float)

    start = time.perf_counter()
    try:
        tau_hat = METHODS[method](os_data, rct_data, n_folds=5, random_state=method_seed)
        metrics = evaluate_cate(tau_hat, tau_true, seed=method_seed + 91, bootstrap_B=40)
        failed = 0
        error = ""
    except Exception as e:
        if strict:
            raise
        metrics = {"rmse": np.nan, "bias": np.nan, "coverage_95": np.nan}
        failed = 1
        error = repr(e)

    return {
        "analysis": "semi-real STAR",
        "q": q,
        "replicate": rep,
        "method": method,
        "method_failed": failed,
        "method_seconds": float(time.perf_counter() - start),
        "error": error,
        **metrics,
        **meta,
    }


def _checkpoint_rows(rows: list[dict], raw_path: Path) -> None:
    pd.DataFrame(rows).to_csv(raw_path, index=False)


def _summarize(raw: pd.DataFrame) -> pd.DataFrame:
    ok = raw[raw["method_failed"].eq(0)].copy()
    summary = (
        ok.groupby(["analysis", "q", "method"], as_index=False)["rmse"]
        .agg(value="mean", sd="std", n_replicates="count")
        .sort_values(["q", "method"])
    )
    summary["se"] = summary["sd"] / np.sqrt(np.maximum(summary["n_replicates"], 1))
    failures = (
        raw.groupby(["analysis", "q", "method"], as_index=False)["method_failed"]
        .sum()
        .rename(columns={"method_failed": "failures"})
    )
    summary = summary.merge(failures, on=["analysis", "q", "method"], how="left")
    summary["failures"] = summary["failures"].fillna(0).astype(int)
    return summary[["analysis", "q", "method", "value", "se", "n_replicates", "failures"]]


def _plot(summary: pd.DataFrame) -> Path:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    ANON_DIR.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7.0, 4.4))
    for method in METHOD_ORDER:
        d = summary[summary["method"].eq(method)].sort_values("q")
        if d.empty:
            continue
        x = d["q"].to_numpy(dtype=float)
        y = d["value"].to_numpy(dtype=float)
        se = np.nan_to_num(d["se"].to_numpy(dtype=float), nan=0.0)
        ax.plot(x, y, marker="o", linewidth=1.9, color=METHOD_COLORS.get(method), label=method)
        ax.fill_between(x, y - se, y + se, color=METHOD_COLORS.get(method), alpha=0.12)

    ax.set_xlabel("RCT cohort fraction q")
    ax.set_ylabel("RMSE of CATE")
    ax.set_title("Semi-real STAR")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best", fontsize=8, ncol=2)
    fig.tight_layout()

    out = FIG_DIR / "fig_realdata_star.pdf"
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig_realdata_star.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    shutil.copy2(out, ANON_DIR / out.name)
    return out


if __name__ == "__main__":
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    ANON_DIR.mkdir(parents=True, exist_ok=True)

    n_reps = _env_int("N_REPS", default=15)
    n_jobs = _env_int("N_JOBS", default=1)
    q_values = [0.25, 0.5, 0.75, 1.0]
    methods = _selected_methods()
    strict = os.environ.get("STRICT_METHODS", "0").strip().lower() in ("1", "true", "yes")

    load_calm_split(q=q_values[0], seed=0)

    raw_path = TABLE_DIR / "realdata_star_replicates.csv"
    summary_path = TABLE_DIR / "realdata_star.csv"

    existing = pd.read_csv(raw_path) if raw_path.exists() else pd.DataFrame()
    if not existing.empty:
        existing = existing.drop_duplicates(["q", "replicate", "method"], keep="last").copy()
    done = set()
    if not existing.empty:
        done = set(zip(existing["q"].astype(float), existing["replicate"].astype(int), existing["method"].astype(str)))

    all_tasks = [
        StarTask(q=float(q), rep=int(rep), method=method, strict=strict)
        for q in q_values
        for rep in range(1, n_reps + 1)
        for method in methods
    ]
    pending_tasks = [task for task in all_tasks if (task.q, task.rep, task.method) not in done]
    cpu_tasks = [task for task in pending_tasks if task.method not in GPU_METHODS]
    gpu_tasks = [task for task in pending_tasks if task.method in GPU_METHODS]

    rows = [] if existing.empty else existing.to_dict("records")
    t0 = time.perf_counter()
    total = len(all_tasks)
    idx = total - len(pending_tasks)
    checkpoint_every = _env_int("CHECKPOINT_EVERY", default=10)
    print(
        f"[semi-real STAR] {len(cpu_tasks)} CPU and {len(gpu_tasks)} GPU fits pending "
        f"({idx}/{total} already complete, N_JOBS={n_jobs})"
    )

    if cpu_tasks and n_jobs > 1:
        mp_ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=n_jobs, mp_context=mp_ctx) as ex:
            futures = {ex.submit(_run_one, task): task for task in cpu_tasks}
            for fut in as_completed(futures):
                rows.append(fut.result())
                idx += 1
                if checkpoint_every > 0 and idx % checkpoint_every == 0:
                    _checkpoint_rows(rows, raw_path)
                    elapsed = (time.perf_counter() - t0) / 60.0
                    print(f"[semi-real STAR CPU] {idx}/{total} fits complete ({elapsed:.1f} min)")
    else:
        for task in cpu_tasks:
            rows.append(_run_one(task))
            idx += 1
            if checkpoint_every > 0 and idx % checkpoint_every == 0:
                _checkpoint_rows(rows, raw_path)
                elapsed = (time.perf_counter() - t0) / 60.0
                print(f"[semi-real STAR CPU] {idx}/{total} fits complete ({elapsed:.1f} min)")

    for task in gpu_tasks:
        rows.append(_run_one(task))
        idx += 1
        if checkpoint_every > 0 and idx % checkpoint_every == 0:
            _checkpoint_rows(rows, raw_path)
            elapsed = (time.perf_counter() - t0) / 60.0
            print(f"[semi-real STAR GPU] {idx}/{total} fits complete ({elapsed:.1f} min)")

    raw = pd.DataFrame(rows)
    raw.to_csv(raw_path, index=False)
    summary = _summarize(raw)
    summary.to_csv(summary_path, index=False)
    fig_path = _plot(summary)
    print(f"Saved {summary_path}")
    print(f"Saved {fig_path}")
