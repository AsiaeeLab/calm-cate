from __future__ import annotations

import os
from pathlib import Path

from common import ROOT, run_experiment


if __name__ == "__main__":
    n_reps = int(os.environ.get("N_REPS", "100"))
    shift_values = [0.0, 0.25, 0.5, 1.0, 2.0, 5.0]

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

    out_csv = ROOT / "results" / "csvs" / "tier2_negative_transfer.csv"
    run_experiment(
        setting_name="shift_magnitude",
        setting_values=shift_values,
        base_config=base_config,
        output_csv=out_csv,
        expected_rows=len(shift_values) * 8 * n_reps,
        n_replicates=n_reps,
    )
