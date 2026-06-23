from __future__ import annotations

import os
from pathlib import Path

from common import ROOT, run_experiment


if __name__ == "__main__":
    n_reps = int(os.environ.get("N_REPS", "100"))
    latent_scale_v_values = [0.0, 0.25, 0.5, 1.0, 2.0]

    base_config = {
        "n_o": 10000,
        "n_r": 500,
        "p_z": 30,
        "p_u": 10,
        "p_v": 20,
        "d_true": 5,
        "sigma_v_sq": 1.0,
        "sigma_u_sq": 0.5,
        # Key: shared latent beyond Z so E[V|U,Z] depends on U.
        "latent_dim": 5,
        "latent_scale_u": 1.0,
        # varied: latent_scale_v
        "signal_weight_z": 0.2,
        "signal_weight_v": 2.0,
        "signal_weight_u": 0.2,
        "measurement_type": "linear",
        "outcome_type": "sinusoidal",
        # Isolate latent dependence (no domain shift).
        "shift_type": "none",
        "shift_magnitude": 0.0,
    }

    out_csv = ROOT / "results" / "csvs" / "tier3_latent_dependence.csv"
    run_experiment(
        setting_name="latent_scale_v",
        setting_values=latent_scale_v_values,
        base_config=base_config,
        output_csv=out_csv,
        expected_rows=len(latent_scale_v_values) * 8 * n_reps,
        n_replicates=n_reps,
    )

