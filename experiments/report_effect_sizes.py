"""Effect-size reporting: win fractions + paired CIs of RMSE gaps.

Reads the experiment CSVs in `code/results/csvs/` and computes:
- Win fractions: how often each method attains the lowest RMSE per replicate.
- Paired 95% CIs for the mean RMSE gap between the best and runner-up methods
  (per setting), using replicate-wise paired differences.

Outputs:
- `code/results/csvs/win_fractions.csv`
- `code/results/csvs/paired_gap_ci.csv`
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils import METHOD_ORDER  # noqa: E402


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


def _read(csv_dir: Path, spec: ExperimentSpec) -> pd.DataFrame:
    path = csv_dir / spec.csv
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}")
    df = pd.read_csv(path)
    needed = {spec.setting_col, "replicate", "method", "rmse"}
    missing = needed - set(df.columns)
    if missing:
        raise ValueError(f"{path.name} missing columns: {sorted(missing)}")
    if "method_failed" in df.columns:
        df = df[df["method_failed"] == 0].copy()
    return df


def _paired_gap_ci(pivot: pd.DataFrame) -> dict:
    """
    pivot: columns=methods (ordered), index=(setting, replicate), values=rmse.
    """
    means = pivot.mean(axis=0, skipna=True)
    order = list(pivot.columns)
    sorted_methods = sorted(order, key=lambda m: (float(means[m]), order.index(m)))
    best, second = sorted_methods[0], sorted_methods[1]

    diffs = pivot[second] - pivot[best]
    diffs = diffs.dropna()
    n = int(diffs.shape[0])
    if n <= 1:
        return {
            "best_method": best,
            "second_method": second,
            "n": n,
            "mean_best": float(means[best]),
            "mean_second": float(means[second]),
            "mean_gap": float("nan"),
            "ci95_low": float("nan"),
            "ci95_high": float("nan"),
        }

    mean_gap = float(diffs.mean())
    sd = float(diffs.std(ddof=1))
    se = sd / math.sqrt(n)
    ci_low = mean_gap - 1.96 * se
    ci_high = mean_gap + 1.96 * se
    return {
        "best_method": best,
        "second_method": second,
        "n": n,
        "mean_best": float(means[best]),
        "mean_second": float(means[second]),
        "mean_gap": mean_gap,
        "ci95_low": float(ci_low),
        "ci95_high": float(ci_high),
    }


def main() -> None:
    csv_dir = ROOT / "results" / "csvs"
    out_dir = csv_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    win_rows = []
    ci_rows = []

    total_wins = {m: 0 for m in METHOD_ORDER}
    total_n = 0
    total_rank_sum = {m: 0.0 for m in METHOD_ORDER}

    for spec in SPECS:
        df = _read(csv_dir, spec)

        # One row per (setting, replicate) with method columns.
        pivot = df.pivot_table(
            index=[spec.setting_col, "replicate"],
            columns="method",
            values="rmse",
            aggfunc="mean",
        ).reindex(columns=METHOD_ORDER)

        # Drop incomplete rows (e.g., method failures in non-strict mode).
        pivot = pivot.dropna(axis=0, how="any")
        if pivot.empty:
            continue

        winners = pivot.idxmin(axis=1)
        counts = winners.value_counts().reindex(METHOD_ORDER, fill_value=0)

        n_comp = int(winners.shape[0])
        total_n += n_comp
        for m in METHOD_ORDER:
            total_wins[m] += int(counts[m])

        ranks = pivot.rank(axis=1, method="first", ascending=True)
        for m in METHOD_ORDER:
            total_rank_sum[m] += float(ranks[m].sum())

        for m in METHOD_ORDER:
            win_rows.append(
                {
                    "spec": spec.name,
                    "method": m,
                    "wins": int(counts[m]),
                    "comparisons": n_comp,
                    "win_frac": float(counts[m] / max(n_comp, 1)),
                    "avg_rank": float(ranks[m].mean()),
                }
            )

        # Paired CI of (runner_up - best) per setting.
        for setting_val, g in pivot.groupby(level=0):
            row = _paired_gap_ci(g.droplevel(0))
            ci_rows.append({"spec": spec.name, spec.setting_col: setting_val, **row})

    # Overall win fractions across all specs/settings.
    overall_rows = []
    for m in METHOD_ORDER:
        overall_rows.append(
            {
                "spec": "OVERALL",
                "method": m,
                "wins": int(total_wins[m]),
                "comparisons": int(total_n),
                "win_frac": float(total_wins[m] / max(total_n, 1)),
                "avg_rank": float(total_rank_sum[m] / max(total_n, 1)),
            }
        )

    win_df = pd.DataFrame(win_rows + overall_rows)
    win_df.to_csv(out_dir / "win_fractions.csv", index=False)

    ci_df = pd.DataFrame(ci_rows)
    ci_df.to_csv(out_dir / "paired_gap_ci.csv", index=False)

    sig = ci_df[(ci_df["ci95_low"] > 0) & np.isfinite(ci_df["ci95_low"])].shape[0]
    total = int(ci_df.shape[0])
    print(f"Wrote: {out_dir / 'win_fractions.csv'}")
    print(f"Wrote: {out_dir / 'paired_gap_ci.csv'}")
    print(f"Settings with CI excluding 0 (runner-up - best): {sig}/{total}")


if __name__ == "__main__":
    main()

