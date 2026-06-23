#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${CODE_DIR}"

export PYTHONUNBUFFERED="${PYTHONUNBUFFERED:-1}"
export N_JOBS="${N_JOBS:-2}"
export N_REPS="${N_REPS:-20}"
export GLOBAL_SEED="${GLOBAL_SEED:-0}"
export MOSAIC_DEVICE="${MOSAIC_DEVICE:-auto}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"

echo "N_JOBS=${N_JOBS} N_REPS=${N_REPS} GLOBAL_SEED=${GLOBAL_SEED} MOSAIC_DEVICE=${MOSAIC_DEVICE}"

python3 -u experiments/run_tier3_latent_dependence.py
python3 -u experiments/run_tier3_measurement_nonlinearity.py
python3 -u experiments/run_tier3_shift_nonlinearity.py
python3 -u experiments/run_tier3_unobserved_confounding.py

python3 -u experiments/generate_figures.py

# Optionally copy generated figures to an external directory.
if [ -n "${CALM_DOC_FIG_DIR:-}" ]; then
    mkdir -p "${CALM_DOC_FIG_DIR}"
    cp -f results/figures/*.pdf "${CALM_DOC_FIG_DIR}/"
fi

