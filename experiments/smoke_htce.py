"""Quick smoke test for HTCE baselines (CPU, fast).

Run:
  python3 code/experiments/smoke_htce.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

# Ensure local package imports work when running from repo root.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.methods.htce import estimate_htce_dr, estimate_htce_t  # noqa: E402


def main() -> None:
    os.environ.setdefault("MOSAIC_DEVICE", "cpu")
    os.environ.setdefault("HTCE_N_ITER", "50")
    os.environ.setdefault("HTCE_BATCH_SIZE", "64")
    os.environ.setdefault("HTCE_LR", "1e-3")
    os.environ.setdefault("HTCE_PATIENCE", "2")
    os.environ.setdefault("HTCE_VAL_SPLIT", "0.2")

    rng = np.random.default_rng(0)
    n_o, n_r = 200, 120
    p_z, p_v, p_u = 6, 4, 5

    Z_os = rng.standard_normal((n_o, p_z))
    V_os = rng.standard_normal((n_o, p_v))
    A_os = 2 * rng.binomial(1, 0.5, n_o) - 1
    tau_os = 0.5 * Z_os[:, 0] - 0.2 * V_os[:, 0]
    Y_os = 1.0 + 0.3 * Z_os[:, 1] + 0.2 * V_os[:, 1] + (A_os == 1) * tau_os + 0.1 * rng.standard_normal(n_o)

    Z_rct = rng.standard_normal((n_r, p_z))
    U_rct = rng.standard_normal((n_r, p_u))
    A_rct = 2 * rng.binomial(1, 0.5, n_r) - 1
    tau_rct = 0.5 * Z_rct[:, 0] + 0.1 * U_rct[:, 0]
    Y_rct = 0.8 + 0.2 * Z_rct[:, 1] + 0.2 * U_rct[:, 1] + (A_rct == 1) * tau_rct + 0.1 * rng.standard_normal(n_r)

    os_data = {"Z": Z_os, "V": V_os, "A": A_os, "Y": Y_os}
    rct_data = {"Z": Z_rct, "U": U_rct, "A": A_rct, "Y": Y_rct}

    tau_t = estimate_htce_t(os_data, rct_data, n_folds=2, random_state=0)
    tau_dr = estimate_htce_dr(os_data, rct_data, n_folds=2, random_state=0)

    assert tau_t.shape == (n_r,)
    assert tau_dr.shape == (n_r,)
    assert np.all(np.isfinite(tau_t))
    assert np.all(np.isfinite(tau_dr))

    print("HTCE smoke test: OK")
    print(f"  HTCE-T  mean={tau_t.mean():.4f} std={tau_t.std():.4f}")
    print(f"  HTCE-DR mean={tau_dr.mean():.4f} std={tau_dr.std():.4f}")


if __name__ == "__main__":
    main()
