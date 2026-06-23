from __future__ import annotations

import os

from common import ROOT, run_experiment


if __name__ == "__main__":
    n_reps = int(os.environ.get("N_REPS", "100"))
    shift_types = ["z_linear", "uz_linear", "uz_sin"]

    base_config = {
        "n_o": 10000,
        "n_r": 500,
        "p_z": 30,
        "p_u": 10,
        "p_v": 20,
        "d_true": 5,
        "sigma_v_sq": 1.0,
        "sigma_u_sq": 0.5,
        # Latent on (not strictly required, but makes U informative).
        "latent_dim": 5,
        "latent_scale_u": 1.0,
        "latent_scale_v": 1.0,
        "signal_weight_z": 1.0,
        "signal_weight_v": 1.0,
        "signal_weight_u": 1.0,
        "measurement_type": "linear",
        "outcome_type": "linear",
        # Arm-specific nonlinear shift is the stress test.
        "shift_magnitude": 2.0,
        "shift_common": False,
        # varied: shift_type
    }

    out_csv = ROOT / "results" / "csvs" / "tier3_shift_nonlinearity.csv"
    run_experiment(
        setting_name="shift_type",
        setting_values=shift_types,
        base_config=base_config,
        output_csv=out_csv,
        expected_rows=len(shift_types) * 8 * n_reps,
        n_replicates=n_reps,
    )

