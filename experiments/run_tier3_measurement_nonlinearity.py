from __future__ import annotations

import os

from common import ROOT, run_experiment


if __name__ == "__main__":
    n_reps = int(os.environ.get("N_REPS", "100"))
    measurement_types = ["linear", "tanh"]

    base_config = {
        "n_o": 10000,
        "n_r": 500,
        "p_z": 30,
        "p_u": 10,
        "p_v": 20,
        "d_true": 5,
        "sigma_v_sq": 1.0,
        "sigma_u_sq": 0.5,
        # Shared latent beyond Z.
        "latent_dim": 5,
        "latent_scale_u": 1.0,
        "latent_scale_v": 1.0,
        "signal_weight_z": 0.2,
        "signal_weight_v": 2.0,
        "signal_weight_u": 0.2,
        # varied: measurement_type (linear vs tanh)
        "measurement_scale": 1.0,
        "outcome_type": "sinusoidal",
        "shift_type": "none",
        "shift_magnitude": 0.0,
        # For tanh+latent, τ_true will be computed via oracle MC (see dgp.py).
        "tau_true_mode": "auto",
    }

    out_csv = ROOT / "results" / "csvs" / "tier3_measurement_nonlinearity.csv"
    run_experiment(
        setting_name="measurement_type",
        setting_values=measurement_types,
        base_config=base_config,
        output_csv=out_csv,
        expected_rows=len(measurement_types) * 8 * n_reps,
        n_replicates=n_reps,
    )

