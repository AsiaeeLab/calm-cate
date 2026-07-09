# CALM: Calibrated Alignment for RCT-Anchored CATE Estimation Under Covariate Mismatch

This repository contains the code for the paper "Improving RCT-Based Treatment
Effect Estimation Under Covariate Mismatch via Calibrated Alignment."

## Overview

CALM (Calibrated Alignment) estimates conditional average treatment effects
(CATE) by anchoring on a randomized controlled trial and borrowing strength from
an observational study whose covariate set only partially overlaps with the
trial. The two studies share some covariates but each also records covariates the
other does not. CALM learns a shared embedding that aligns the overlapping
information across the two studies, fits an outcome model on the larger
observational sample within that embedding, and then calibrates the borrowed
outcome model against the trial so that the final CATE estimate stays anchored to
the unbiased randomized data. The result keeps the variance reduction from
borrowing while protecting against bias when the observational study and the
trial disagree.

### Method naming

In the code the method is named MOSAIC, which is an earlier name for the same
method. The mapping is:

- `MOSAIC` == CALM
- `mosaic_linear.py` == CALM-Lin (linear encoder)
- `mosaic_nn.py` == CALM-NN (neural encoder)

The public method labels (CALM-Lin, CALM-NN) are used in the result tables and
figures.

### Methods compared

- Naive
- RACER
- S-R-OSCAR
- M-R-OSCAR
- CALM-Lin
- CALM-NN
- HTCE-T
- HTCE-DR

## Installation

Developed and tested with Python 3.10.

```bash
pip install -r requirements.txt
```

## Reproduction notebooks

Guided Jupyter notebooks in [`notebooks/`](notebooks/) walk through every table
and figure step by step, calling the package's own functions with commentary.
Each notebook loads a **precomputed** result that ships in `results/`, so it
reproduces the paper's numbers the moment you open it — no re-run required — and
also shows the exact script and environment variables that regenerate that
result.

| Notebook | Paper artifacts |
|---|---|
| `00_setup_and_overview.ipynb` | orientation, the eight estimators, an end-to-end sanity demo |
| `01_synthetic_experiments.ipynb` | Table 1, Figure 1, and the baseline + nonlinear appendix figures |
| `02_ihdp_benchmark.ipynb` | the IHDP benchmark figure |
| `03_realdata_gps.ipynb` | the GPS real-data table |
| `04_realdata_star.ipynb` | the STAR real-data table |
| `05_diagnostics_proxy_and_lipschitz.ipynb` | the alignment-proxy figure and the Lipschitz table |

> Exception: notebook `03` (GPS) ships **no** precomputed results — the Greenlight cohort is under a
> data-use agreement. It regenerates its table locally from your own licensed `GPS_CLEAN_DIR`
> extract; every other notebook renders from shipped results on open.

```bash
pip install notebook
jupyter notebook notebooks/
```

## Reproducing the results

By default all output lands under `./results` (tables in `results/tables`,
figures in `results/figures`). Override the root with the `CALM_RESULTS_ROOT`
environment variable.

Synthetic simulation grid:

```bash
bash experiments/run_all.sh
```

The simulation driver reads a few environment knobs: `N_JOBS` (parallel
workers), `N_REPS` (replicates per setting), `GLOBAL_SEED` (base random seed),
and `MOSAIC_DEVICE` (`auto`, `cpu`, or `cuda` for the neural encoder).

IHDP benchmark:

```bash
python3 experiments/run_ihdp_benchmark.py
```

GPS (Greenlight Plus Study) real-data analysis:

```bash
python3 experiments/run_gps_realdata.py
```

STAR real-data analysis:

```bash
python3 experiments/run_star_realdata.py
```

Diagnostic proxy for the alignment quality:

```bash
python3 experiments/run_rphi_proxy.py
```

Lipschitz constants:

```bash
python3 experiments/run_lipschitz.py
```

## Paper to code map

| Paper element            | Script                                   |
|--------------------------|------------------------------------------|
| Synthetic simulation grid | `experiments/run_all.sh` (and the `run_tier*.py` runners) |
| Simulation figures        | `experiments/generate_figures.py`        |
| IHDP benchmark            | `experiments/run_ihdp_benchmark.py`      |
| GPS real-data results     | `experiments/run_gps_realdata.py`        |
| STAR real-data results    | `experiments/run_star_realdata.py`       |
| Alignment proxy diagnostic | `experiments/run_rphi_proxy.py`         |
| Lipschitz constants       | `experiments/run_lipschitz.py`           |

## Data availability

STAR is public (Project STAR). The data are distributed through the Harvard
Dataverse and the Project STAR archive. Download the student-level file, place
it on disk, and point the loader at it with the `STAR_DATA_CSV` environment
variable (default `./data/STAR_Students.csv`).

GPS (Greenlight Plus Study) is governed by a data-use agreement and is not
redistributed here. If you have a licensed extract, point the loader at your
cleaned copy with the `GPS_CLEAN_DIR` environment variable (default
`./data/gps_clean`).

The IHDP benchmark data are obtained through the standard IHDP setup used in the
CATE literature.
