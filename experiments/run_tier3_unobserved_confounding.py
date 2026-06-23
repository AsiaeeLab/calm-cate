from __future__ import annotations

import os

from common import ROOT, run_experiment


if __name__ == "__main__":
    n_reps = int(os.environ.get("N_REPS", "100"))
    strengths = [0.0, 0.5, 1.0, 2.0, 4.0]

    base_config = {
        "n_o": 10000,
        "n_r": 500,
        "p_z": 30,
        "p_u": 10,
        "p_v": 20,
        "d_true": 5,
        "sigma_v_sq": 1.0,
        "sigma_u_sq": 0.5,
        # Outcomes depend on U, but OS treatment also depends on (hidden) U.
        "signal_weight_z": 1.0,
        "signal_weight_v": 1.0,
        "signal_weight_u": 1.0,
        "measurement_type": "linear",
        "outcome_type": "linear",
        "shift_type": "none",
        "shift_magnitude": 0.0,
        # varied: os_confounding_u_strength
        "os_confounding_u_dim": 10,
    }

    out_csv = ROOT / "results" / "csvs" / "tier3_unobserved_confounding.csv"
    run_experiment(
        setting_name="os_confounding_u_strength",
        setting_values=strengths,
        base_config=base_config,
        output_csv=out_csv,
        expected_rows=len(strengths) * 8 * n_reps,
        n_replicates=n_reps,
    )

