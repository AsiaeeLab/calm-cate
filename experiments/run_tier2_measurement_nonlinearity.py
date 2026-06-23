from __future__ import annotations

import os

from common import ROOT, run_experiment


if __name__ == "__main__":
    n_reps = int(os.environ.get("N_REPS", "100"))
    measurement_types = ["linear", "tanh"]

    # Nonlinear measurement regime intended to favor representation learning.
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
        "measurement_type": "linear",
        # Only used when measurement_type != "linear".
        "measurement_scale": 2.0,
        "shift_magnitude": 0.5,
    }

    out_csv = ROOT / "results" / "csvs" / "tier2_measurement_nonlinearity.csv"
    run_experiment(
        setting_name="measurement_type",
        setting_values=measurement_types,
        base_config=base_config,
        output_csv=out_csv,
        expected_rows=len(measurement_types) * 8 * n_reps,
        n_replicates=n_reps,
    )

