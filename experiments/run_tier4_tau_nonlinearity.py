from __future__ import annotations

import os

from common import ROOT, run_experiment


if __name__ == "__main__":
    n_reps = int(os.environ.get("N_REPS", "100"))
    tau_freq_values = [0.5, 1.0, 1.5, 2.0]

    base_config = {
        "n_o": 10000,
        "n_r": 500,
        "p_z": 30,
        "p_u": 10,
        "p_v": 20,
        "d_true": 5,
        # Lower measurement noise so E[V|U,Z] is informative and τ^r(u,z) has
        # nontrivial variation (avoid damping-to-zero).
        "sigma_v_sq": 0.1,
        "sigma_u_sq": 0.1,
        # Ensure U provides information about V beyond Z.
        "latent_dim": 5,
        "latent_scale_u": 2.0,
        "latent_scale_v": 2.0,
        # Make the effect depend primarily on the V-driven latent signal.
        "signal_weight_z": 0.0,
        "signal_weight_v": 2.0,
        "signal_weight_u": 0.0,
        "measurement_type": "linear",
        # Varied: tau_freq
        "outcome_type": "tau_sin",
        "tau_strength": 2.0,
        # Isolate treatment-effect nonlinearity: no shift.
        "shift_type": "none",
        "shift_magnitude": 0.0,
    }

    out_csv = ROOT / "results" / "csvs" / "tier4_tau_nonlinearity.csv"
    run_experiment(
        setting_name="tau_freq",
        setting_values=tau_freq_values,
        base_config=base_config,
        output_csv=out_csv,
        expected_rows=len(tau_freq_values) * 8 * n_reps,
        n_replicates=n_reps,
    )
