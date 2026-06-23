from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils import METHOD_COLORS, METHOD_ORDER, METHOD_RENAME

CSV_DIR = ROOT / "results" / "csvs"
FIG_DIR = ROOT / "results" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


sns.set_theme(style="whitegrid", context="paper")

# --- Grouped-band configuration -----------------------------------------
# These four calibration-pipeline methods are nearly identical numerically
# in most settings, so we render them as a single shaded band.
CALIB_GROUP = ["RACER", "SR-OSCAR", "MR-OSCAR", "CALM-Lin"]
CALIB_BAND_COLOR = "#4477AA"          # steel blue
CALIB_BAND_LABEL = "Calibration group\n(RACER, SR/MR-OSCAR, CALM-Lin)"

# Methods plotted as individual lines (visually distinct from the band).
INDIVIDUAL_METHODS = [
    ("Naive",    {"color": "gray",       "ls": "-",  "marker": "s", "lw": 1.8, "ms": 5}),
    ("CALM-NN",  {"color": "darkgreen",  "ls": "-",  "marker": "*", "lw": 2.5, "ms": 10}),
    ("HTCE-T",   {"color": "orange",     "ls": ":",  "marker": "v", "lw": 1.8, "ms": 5}),
    ("HTCE-DR",  {"color": "darkorange", "ls": ":",  "marker": "X", "lw": 1.8, "ms": 5}),
]


def _rename_methods(df: pd.DataFrame) -> pd.DataFrame:
    """Apply METHOD_RENAME to the 'method' column so old CSVs use current names."""
    if "method" in df.columns:
        df["method"] = df["method"].replace(METHOD_RENAME)
    return df


def _save(fig, stem: str):
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def _method_stats(df: pd.DataFrame, method: str, x_col: str):
    """Return (x, mean, se) arrays for one method."""
    d = df[df["method"] == method]
    if d.empty:
        return None, None, None
    stats = d.groupby(x_col)["rmse"].agg(mean="mean", std="std", count="count").reset_index()
    stats = stats.sort_values(x_col)
    x = stats[x_col].to_numpy(dtype=float)
    mean = stats["mean"].to_numpy(dtype=float)
    se = stats["std"].to_numpy(dtype=float) / np.sqrt(np.maximum(stats["count"].to_numpy(dtype=float), 1.0))
    se = np.nan_to_num(se, nan=0.0, posinf=0.0, neginf=0.0)
    return x, mean, se


def line_mean_se_plot(df: pd.DataFrame, x_col: str, stem: str, xlabel: str, x_log: bool = False):
    fig, ax = plt.subplots(figsize=(8, 5))

    # --- 1. Calibration-group band (min–max of group means ± SE) ---------
    group_means, group_lo, group_hi = [], [], []
    group_x = None
    for m in CALIB_GROUP:
        x, mean, se = _method_stats(df, m, x_col)
        if x is None:
            continue
        group_x = x
        group_means.append(mean)
        group_lo.append(mean - se)
        group_hi.append(mean + se)

    if group_x is not None and group_means:
        stack_mean = np.column_stack(group_means)
        stack_lo = np.column_stack(group_lo)
        stack_hi = np.column_stack(group_hi)
        band_mid = np.mean(stack_mean, axis=1)
        band_lo = np.min(stack_lo, axis=1)
        band_hi = np.max(stack_hi, axis=1)

        ax.plot(group_x, band_mid, color=CALIB_BAND_COLOR, linewidth=2.2,
                linestyle="-", label=CALIB_BAND_LABEL, zorder=3)
        ax.fill_between(group_x, band_lo, band_hi,
                        color=CALIB_BAND_COLOR, alpha=0.18, zorder=2)

    # --- 2. Individual methods -------------------------------------------
    for method, sty in INDIVIDUAL_METHODS:
        x, mean, se = _method_stats(df, method, x_col)
        if x is None:
            continue
        ax.plot(
            x, mean,
            label=method,
            color=sty["color"],
            linestyle=sty["ls"],
            linewidth=sty["lw"],
            marker=sty["marker"],
            markersize=sty["ms"],
            markeredgecolor="white",
            markeredgewidth=0.5,
            zorder=4,
        )
        ax.fill_between(x, mean - se, mean + se, color=sty["color"], alpha=0.10)

    ax.set_xlabel(xlabel)
    ax.set_ylabel("RMSE of CATE")
    if x_log:
        ax.set_xscale("log")
    ax.legend(loc="best", fontsize=8, ncol=2)
    _save(fig, stem)


# === Per-experiment plot functions ========================================

def plot_imputation():
    df = _rename_methods(pd.read_csv(CSV_DIR / "tier1_imputation_difficulty.csv"))
    line_mean_se_plot(
        df,
        x_col="sigma_v_sq",
        stem="rmse_vs_imputation_difficulty",
        xlabel=r"$\sigma_V^2$",
        x_log=True,
    )


def plot_intrinsic_dim():
    df = _rename_methods(pd.read_csv(CSV_DIR / "tier1_intrinsic_dim.csv"))
    line_mean_se_plot(
        df,
        x_col="d_true",
        stem="rmse_vs_intrinsic_dim",
        xlabel="Intrinsic Dimension (d_true)",
        x_log=False,
    )


def plot_sample_size():
    df = _rename_methods(pd.read_csv(CSV_DIR / "tier1_sample_size.csv"))
    line_mean_se_plot(
        df,
        x_col="n_r",
        stem="rmse_vs_sample_size",
        xlabel="RCT Sample Size (n_r)",
        x_log=True,
    )


def plot_nonlinear_bar():
    df = _rename_methods(pd.read_csv(CSV_DIR / "tier2_nonlinearity.csv"))
    summary = df.groupby(["outcome_type", "method"], as_index=False)["rmse"].mean()

    fig, ax = plt.subplots(figsize=(10, 5))
    order = ["linear", "quadratic", "sinusoidal"]
    sns.barplot(
        data=summary,
        x="outcome_type",
        y="rmse",
        hue="method",
        order=order,
        hue_order=METHOD_ORDER,
        palette=METHOD_COLORS,
        ax=ax,
    )
    ax.set_xlabel("Outcome Type")
    ax.set_ylabel("RMSE of CATE")
    ax.legend(loc="upper left", fontsize=8, ncol=2)
    _save(fig, "nonlinear_comparison")


def plot_negative_transfer():
    df = _rename_methods(pd.read_csv(CSV_DIR / "tier2_negative_transfer.csv"))
    line_mean_se_plot(
        df,
        x_col="shift_magnitude",
        stem="negative_transfer",
        xlabel="Outcome Shift Magnitude",
        x_log=False,
    )


def plot_shared_proportion():
    df = _rename_methods(pd.read_csv(CSV_DIR / "tier2_shared_proportion.csv"))
    line_mean_se_plot(
        df,
        x_col="shared_proportion",
        stem="rmse_vs_shared_proportion",
        xlabel="Shared Covariate Proportion",
        x_log=False,
    )


def plot_ihdp_benchmark():
    path = CSV_DIR / "ihdp_benchmark.csv"
    if not path.exists():
        print("IHDP benchmark CSV not found; skipping IHDP figure.")
        return

    df = _rename_methods(pd.read_csv(path))
    if "method_failed" in df.columns:
        df = df[df["method_failed"] == 0]
    if df.empty:
        print("IHDP benchmark CSV has no successful rows; skipping IHDP figure.")
        return

    stats = df.groupby("method")["rmse"].agg(mean="mean", std="std", count="count").reset_index()
    stats["se"] = stats["std"] / np.sqrt(np.maximum(stats["count"], 1))
    stats = stats.set_index("method").reindex(METHOD_ORDER).reset_index()

    fig, ax = plt.subplots(figsize=(10, 4))
    x = np.arange(len(METHOD_ORDER))
    mean = stats["mean"].to_numpy(dtype=float)
    se = np.nan_to_num(stats["se"].to_numpy(dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
    colors = [METHOD_COLORS[m] for m in METHOD_ORDER]

    ax.bar(x, mean, color=colors, alpha=0.9)
    ax.errorbar(x, mean, yerr=se, fmt="none", ecolor="black", elinewidth=1, capsize=3)

    ax.set_xticks(x)
    ax.set_xticklabels(METHOD_ORDER, rotation=30, ha="right")
    ax.set_xlabel("Method")
    ax.set_ylabel("RMSE of CATE")
    _save(fig, "ihdp_benchmark")


def plot_latent_dependence():
    path = CSV_DIR / "tier3_latent_dependence.csv"
    if not path.exists():
        print("Latent-dependence CSV not found; skipping latent-dependence figure.")
        return
    df = _rename_methods(pd.read_csv(path))
    line_mean_se_plot(
        df,
        x_col="latent_scale_v",
        stem="rmse_vs_latent_dependence",
        xlabel=r"Latent dependence scale ($\alpha_v$)",
        x_log=False,
    )


def plot_unobserved_confounding():
    path = CSV_DIR / "tier3_unobserved_confounding.csv"
    if not path.exists():
        print("Unobserved-confounding CSV not found; skipping unobserved-confounding figure.")
        return
    df = _rename_methods(pd.read_csv(path))
    line_mean_se_plot(
        df,
        x_col="os_confounding_u_strength",
        stem="rmse_vs_unobserved_confounding",
        xlabel=r"OS hidden-$U$ confounding strength",
        x_log=False,
    )


def plot_measurement_nonlinearity():
    path = CSV_DIR / "tier3_measurement_nonlinearity.csv"
    if not path.exists():
        print("Measurement-nonlinearity CSV not found; skipping measurement-nonlinearity figure.")
        return
    df = _rename_methods(pd.read_csv(path))
    summary = df.groupby(["measurement_type", "method"], as_index=False)["rmse"].mean()

    fig, ax = plt.subplots(figsize=(10, 5))
    order = ["linear", "tanh"]
    sns.barplot(
        data=summary,
        x="measurement_type",
        y="rmse",
        hue="method",
        order=order,
        hue_order=METHOD_ORDER,
        palette=METHOD_COLORS,
        ax=ax,
    )
    ax.set_xlabel("Measurement Type (U,V generation)")
    ax.set_ylabel("RMSE of CATE")
    ax.legend(loc="upper left", fontsize=8, ncol=2)
    _save(fig, "measurement_nonlinearity")


def plot_shift_nonlinearity():
    path = CSV_DIR / "tier3_shift_nonlinearity.csv"
    if not path.exists():
        print("Shift-nonlinearity CSV not found; skipping shift-nonlinearity figure.")
        return
    df = _rename_methods(pd.read_csv(path))
    summary = df.groupby(["shift_type", "method"], as_index=False)["rmse"].mean()

    fig, ax = plt.subplots(figsize=(10, 5))
    order = ["z_linear", "uz_linear", "uz_sin"]
    sns.barplot(
        data=summary,
        x="shift_type",
        y="rmse",
        hue="method",
        order=order,
        hue_order=METHOD_ORDER,
        palette=METHOD_COLORS,
        ax=ax,
    )
    ax.set_xlabel("RCT Shift Type (arm-specific)")
    ax.set_ylabel("RMSE of CATE")
    ax.legend(loc="upper left", fontsize=8, ncol=2)
    _save(fig, "shift_nonlinearity")


def plot_tau_nonlinearity():
    path = CSV_DIR / "tier4_tau_nonlinearity.csv"
    if not path.exists():
        print("Tau-nonlinearity CSV not found; skipping tau-nonlinearity figure.")
        return
    df = _rename_methods(pd.read_csv(path))
    line_mean_se_plot(
        df,
        x_col="tau_freq",
        stem="rmse_vs_tau_nonlinearity",
        xlabel=r"Treatment-effect nonlinearity frequency ($\omega$)",
        x_log=False,
    )


def plot_signal_weight_z():
    path = CSV_DIR / "tier4_signal_weight_z.csv"
    if not path.exists():
        print("Signal-weight-z CSV not found; skipping signal-weight-z figure.")
        return
    df = _rename_methods(pd.read_csv(path))
    line_mean_se_plot(
        df,
        x_col="signal_weight_z",
        stem="rmse_vs_signal_weight_z",
        xlabel=r"Shared-covariate signal weight ($w_Z$)",
        x_log=False,
    )


def plot_tier4_sample_size():
    path = CSV_DIR / "tier4_sample_size.csv"
    if not path.exists():
        print("Tier4 sample-size CSV not found; skipping tier4 sample-size figure.")
        return
    df = _rename_methods(pd.read_csv(path))
    line_mean_se_plot(
        df,
        x_col="n_r",
        stem="rmse_vs_tier4_sample_size",
        xlabel="RCT Sample Size ($n_r$)",
        x_log=True,
    )


def plot_latent_scale():
    path = CSV_DIR / "tier4_latent_scale.csv"
    if not path.exists():
        print("Latent-scale CSV not found; skipping latent-scale figure.")
        return
    df = _rename_methods(pd.read_csv(path))
    line_mean_se_plot(
        df,
        x_col="latent_scale_u",
        stem="rmse_vs_latent_scale",
        xlabel=r"Latent coupling strength ($\alpha_U$)",
        x_log=False,
    )


def plot_cate_form():
    """Bar chart comparing methods across nonlinear CATE functional forms."""
    path = CSV_DIR / "tier4_cate_form.csv"
    if not path.exists():
        print("CATE-form CSV not found; skipping cate-form figure.")
        return
    df = _rename_methods(pd.read_csv(path))
    summary = df.groupby(["outcome_type", "method"], as_index=False)["rmse"].mean()

    fig, ax = plt.subplots(figsize=(10, 5))
    order = ["tau_sin", "tau_quad", "tau_abs"]
    labels = {"tau_sin": "Sinusoidal", "tau_quad": "Quadratic", "tau_abs": "Absolute"}
    summary["outcome_label"] = summary["outcome_type"].map(labels)
    sns.barplot(
        data=summary,
        x="outcome_label",
        y="rmse",
        hue="method",
        order=[labels[o] for o in order],
        hue_order=METHOD_ORDER,
        palette=METHOD_COLORS,
        ax=ax,
    )
    ax.set_xlabel("CATE Functional Form")
    ax.set_ylabel("RMSE of CATE")
    ax.legend(loc="upper left", fontsize=8, ncol=2)
    _save(fig, "cate_form_comparison")


if __name__ == "__main__":
    plot_imputation()
    plot_intrinsic_dim()
    plot_sample_size()
    plot_nonlinear_bar()
    plot_negative_transfer()
    plot_shared_proportion()
    plot_ihdp_benchmark()
    plot_latent_dependence()
    plot_unobserved_confounding()
    plot_measurement_nonlinearity()
    plot_shift_nonlinearity()
    plot_tau_nonlinearity()
    plot_signal_weight_z()
    plot_tier4_sample_size()
    plot_latent_scale()
    plot_cate_form()
    print(f"Figures written to {FIG_DIR}")
