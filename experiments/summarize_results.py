from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils import METHOD_ORDER


@dataclass(frozen=True)
class ExperimentSpec:
    name: str
    csv: str
    setting_col: str


SPECS = [
    ExperimentSpec("imputation_difficulty", "tier1_imputation_difficulty.csv", "sigma_v_sq"),
    ExperimentSpec("intrinsic_dim", "tier1_intrinsic_dim.csv", "d_true"),
    ExperimentSpec("sample_size", "tier1_sample_size.csv", "n_r"),
    ExperimentSpec("nonlinearity", "tier2_nonlinearity.csv", "outcome_type"),
    ExperimentSpec("negative_transfer", "tier2_negative_transfer.csv", "shift_magnitude"),
    ExperimentSpec("shared_proportion", "tier2_shared_proportion.csv", "shared_proportion"),
]


LATEX_METHOD = {
    "Naive": "Naive",
    "RACER": r"\RACER",
    "SR-OSCAR": r"\SROSCAR",
    "MR-OSCAR": r"\MROSCAR",
    "MOSAIC-Lin": r"\MOSAIC-Lin",
    "MOSAIC-NN": r"\MOSAIC-NN",
    "HTCE-T": "HTCE-T",
    "HTCE-DR": "HTCE-DR",
}


def _read(csv_dir: Path, spec: ExperimentSpec) -> pd.DataFrame:
    path = csv_dir / spec.csv
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}")
    df = pd.read_csv(path)
    missing = {spec.setting_col, "method", "rmse"} - set(df.columns)
    if missing:
        raise ValueError(f"{path.name} missing columns: {sorted(missing)}")
    return df


def _mean_rmse(df: pd.DataFrame, setting_col: str) -> pd.DataFrame:
    return (
        df.groupby([setting_col, "method"], as_index=False)["rmse"]
        .mean()
        .rename(columns={"rmse": "mean_rmse"})
    )


def _winners(summary: pd.DataFrame, setting_col: str) -> pd.DataFrame:
    # Deterministic argmin per setting; ties broken by METHOD_ORDER.
    order = {m: i for i, m in enumerate(METHOD_ORDER)}
    g = summary.copy()
    g["__ord"] = g["method"].map(order).fillna(10_000).astype(int)
    g = g.sort_values([setting_col, "mean_rmse", "__ord"], kind="mergesort")
    g = g.drop_duplicates(subset=[setting_col], keep="first")
    return g[[setting_col, "method", "mean_rmse"]]


def print_win_counts(csv_dir: Path) -> dict[str, int]:
    total_counts: dict[str, int] = {m: 0 for m in METHOD_ORDER}
    total_settings = 0

    print("== Overall win counts (lowest mean RMSE per setting) ==")
    for spec in SPECS:
        df = _read(csv_dir, spec)
        summary = _mean_rmse(df, spec.setting_col)
        win = _winners(summary, spec.setting_col)
        counts = win["method"].value_counts().reindex(METHOD_ORDER, fill_value=0).to_dict()
        n_settings = int(win.shape[0])
        total_settings += n_settings
        for m, c in counts.items():
            total_counts[m] += int(c)

        print(f"- {spec.name}: {n_settings} settings")
        winners = ", ".join([f"{m}={counts[m]}" for m in METHOD_ORDER if counts[m] > 0])
        print(f"  {winners}")

    print(f"- TOTAL: {total_settings} settings")
    winners = ", ".join([f"{m}={total_counts[m]}" for m in METHOD_ORDER if total_counts[m] > 0])
    print(f"  {winners}")
    print()
    return total_counts


def _format_num(x: float) -> str:
    return f"{x:.2f}"


def print_table1(csv_dir: Path) -> None:
    # Matches doc/main.tex Table 1 columns.
    df_imp = _read(csv_dir, SPECS[0])
    df_nonlin = _read(csv_dir, SPECS[3])

    imp_vals = [0.1, 0.5, 1.0, 2.0]
    out_vals = ["quadratic", "sinusoidal"]

    imp_sum = _mean_rmse(df_imp[df_imp["sigma_v_sq"].isin(imp_vals)], "sigma_v_sq")
    non_sum = _mean_rmse(df_nonlin[df_nonlin["outcome_type"].isin(out_vals)], "outcome_type")

    # Determine per-column winners (unrounded).
    imp_min = imp_sum.groupby("sigma_v_sq")["mean_rmse"].min().to_dict()
    non_min = non_sum.groupby("outcome_type")["mean_rmse"].min().to_dict()

    # Build lookup.
    imp_lookup = (
        imp_sum.set_index(["sigma_v_sq", "method"])["mean_rmse"].to_dict()
        if not imp_sum.empty
        else {}
    )
    non_lookup = (
        non_sum.set_index(["outcome_type", "method"])["mean_rmse"].to_dict()
        if not non_sum.empty
        else {}
    )

    print("== LaTeX rows for Table 1 (mean RMSE; bold=min per column) ==")
    for method in METHOD_ORDER:
        cells = []
        for v in imp_vals:
            m = float(imp_lookup[(v, method)])
            s = _format_num(m)
            if np.isclose(m, float(imp_min[v])):
                s = rf"\\textbf{{{s}}}"
            cells.append(s)
        for o in out_vals:
            m = float(non_lookup[(o, method)])
            s = _format_num(m)
            if np.isclose(m, float(non_min[o])):
                s = rf"\\textbf{{{s}}}"
            cells.append(s)
        name = LATEX_METHOD.get(method, method)
        row = " & ".join([name, *cells]) + r" \\"
        print(row)
    print()


if __name__ == "__main__":
    csv_dir = ROOT / "results" / "csvs"
    print(f"Reading CSVs from {csv_dir}")
    print_win_counts(csv_dir)
    print_table1(csv_dir)
