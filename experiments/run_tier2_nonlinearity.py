from __future__ import annotations

import os
from pathlib import Path

from common import ROOT, run_experiment


if __name__ == "__main__":
    n_reps = int(os.environ.get("N_REPS", "100"))
    outcomes = ["linear", "quadratic", "sinusoidal"]

    base_config = {
        "n_o": 10000,
        "n_r": 500,
        "p_z": 30,
        "p_u": 10,
        "p_v": 20,
        "d_true": 5,
        "sigma_v_sq": 1.0,
        "sigma_u_sq": 0.5,
        "outcome_type": "linear",
        "shift_magnitude": 0.5,
    }

    out_csv = ROOT / "results" / "csvs" / "tier2_nonlinearity.csv"
    run_experiment(
        setting_name="outcome_type",
        setting_values=outcomes,
        base_config=base_config,
        output_csv=out_csv,
        expected_rows=len(outcomes) * 8 * n_reps,
        n_replicates=n_reps,
    )
