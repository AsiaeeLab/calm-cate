from __future__ import annotations

import os

from common import ROOT, run_experiment


if __name__ == "__main__":
    n_reps = int(os.environ.get("N_REPS", "100"))
    outcome_type_values = ["tau_sin", "tau_quad", "tau_abs"]

    base_config = {
        "n_o": 10000,
        "n_r": 500,
        "p_z": 30,
        "p_u": 10,
        "p_v": 20,
        "d_true": 5,
        "sigma_v_sq": 0.1,
        "sigma_u_sq": 0.1,
        "latent_dim": 5,
        "latent_scale_u": 2.0,
        "latent_scale_v": 2.0,
        "signal_weight_z": 0.0,
        "signal_weight_v": 2.0,
        "signal_weight_u": 0.0,
        "measurement_type": "linear",
        # VARIED: outcome_type
        "tau_strength": 2.0,
        "tau_freq": 1.5,
        "shift_type": "none",
        "shift_magnitude": 0.0,
    }

    out_csv = ROOT / "results" / "csvs" / "tier4_cate_form.csv"
    run_experiment(
        setting_name="outcome_type",
        setting_values=outcome_type_values,
        base_config=base_config,
        output_csv=out_csv,
        expected_rows=len(outcome_type_values) * 8 * n_reps,
        n_replicates=n_reps,
    )

