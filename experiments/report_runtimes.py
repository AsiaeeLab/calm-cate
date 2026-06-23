"""Summarize per-method wall-clock runtime from experiment CSVs.

Requires CSVs generated after the runtime instrumentation change (i.e., with a
`method_seconds` column).

Outputs:
- `code/results/csvs/runtime_summary.csv`
"""

from __future__ import annotations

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


SPECS = [
    ExperimentSpec("imputation_difficulty", "tier1_imputation_difficulty.csv"),
    ExperimentSpec("intrinsic_dim", "tier1_intrinsic_dim.csv"),
    ExperimentSpec("sample_size", "tier1_sample_size.csv"),
    ExperimentSpec("nonlinearity", "tier2_nonlinearity.csv"),
    ExperimentSpec("negative_transfer", "tier2_negative_transfer.csv"),
    ExperimentSpec("shared_proportion", "tier2_shared_proportion.csv"),
    ExperimentSpec("ihdp", "ihdp_benchmark.csv"),
]


def main() -> None:
    csv_dir = ROOT / "results" / "csvs"
    rows = []

    for spec in SPECS:
        path = csv_dir / spec.csv
        if not path.exists():
            continue
        df = pd.read_csv(path)
        if "method_seconds" not in df.columns:
            continue
        if "method_failed" in df.columns:
            df = df[df["method_failed"] == 0].copy()
        if df.empty:
            continue

        s = (
            df.groupby("method")["method_seconds"]
            .agg(mean_seconds="mean", median_seconds="median", count="count")
            .reindex(METHOD_ORDER)
            .reset_index()
        )
        s.insert(0, "spec", spec.name)
        rows.append(s)

    if not rows:
        raise SystemExit("No runtime data found (missing `method_seconds` columns).")

    out = pd.concat(rows, ignore_index=True)
    out_path = csv_dir / "runtime_summary.csv"
    out.to_csv(out_path, index=False)
    print(f"Wrote: {out_path}")


if __name__ == "__main__":
    main()

