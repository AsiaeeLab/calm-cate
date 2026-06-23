from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import run_experiment


ROOT = Path(__file__).resolve().parents[1]
RESULTS_ROOT = Path(
    os.environ.get("CALM_RESULTS_ROOT", str(ROOT / "results"))
)
TABLE_DIR = RESULTS_ROOT / "tables"
FIG_DIR = RESULTS_ROOT / "figures"
ANON_DIR = RESULTS_ROOT / "for_upload"


BASELINE_CONFIG = {
    "n_o": 10000,
    "n_r": 500,
    "p_z": 30,
    "p_u": 10,
    "p_v": 20,
    "d_true": 5,
    "sigma_v_sq": 1.0,
    "sigma_u_sq": 0.5,
    "outcome_type": "linear",
    "shift_magnitude": 0.5,
}

TIER4_CONFIG = {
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
    "outcome_type": "tau_sin",
    "tau_strength": 2.0,
    "tau_freq": 1.5,
    "shift_type": "none",
    "shift_magnitude": 0.0,
}


def _setting(regime: str, experiment: str, **kwargs) -> dict:
    return {"_regime": regime, "_experiment": experiment, **kwargs}


def _cfg(base: dict, **overrides) -> dict:
    out = dict(base)
    out.update(overrides)
    return out


def build_51_setting_suite() -> list[dict]:
    settings: list[dict] = []

    for n_r in [100, 250, 500, 1000, 2000]:
        settings.append(_setting("baseline", "tier1_sample_size", **_cfg(BASELINE_CONFIG, n_r=n_r)))
    for sigma_v_sq in [0.1, 0.25, 0.5, 1.0, 2.0]:
        settings.append(
            _setting("baseline", "tier1_imputation_difficulty", **_cfg(BASELINE_CONFIG, sigma_v_sq=sigma_v_sq))
        )
    for d_true in [2, 3, 5, 10, 15, 20]:
        settings.append(_setting("baseline", "tier1_intrinsic_dim", **_cfg(BASELINE_CONFIG, d_true=d_true)))
    for outcome_type in ["linear", "quadratic", "sinusoidal"]:
        settings.append(_setting("baseline", "tier2_nonlinearity", **_cfg(BASELINE_CONFIG, outcome_type=outcome_type)))
    for shift_magnitude in [0.0, 0.25, 0.5, 1.0, 2.0, 5.0]:
        settings.append(
            _setting("baseline", "tier2_negative_transfer", **_cfg(BASELINE_CONFIG, shift_magnitude=shift_magnitude))
        )
    for p_z, p_v in [(15, 35), (25, 25), (35, 15), (45, 5)]:
        settings.append(
            _setting(
                "baseline",
                "tier2_shared_proportion",
                **_cfg(BASELINE_CONFIG, p_z=p_z, p_v=p_v),
                _shared_proportion=p_z / (p_z + p_v),
            )
        )

    for tau_freq in [0.5, 1.0, 1.5, 2.0]:
        settings.append(_setting("nonlinear", "tier4_tau_nonlinearity", **_cfg(TIER4_CONFIG, tau_freq=tau_freq)))
    for signal_weight_z in [0.0, 0.5, 1.0, 1.5, 2.0]:
        settings.append(
            _setting("nonlinear", "tier4_signal_weight_z", **_cfg(TIER4_CONFIG, signal_weight_z=signal_weight_z))
        )
    for n_r in [100, 200, 500, 1000, 2000]:
        settings.append(_setting("nonlinear", "tier4_sample_size", **_cfg(TIER4_CONFIG, n_r=n_r)))
    for latent_scale_u in [0.5, 1.0, 2.0, 3.0, 4.0]:
        settings.append(
            _setting("nonlinear", "tier4_latent_scale", **_cfg(TIER4_CONFIG, latent_scale_u=latent_scale_u))
        )
    for outcome_type in ["tau_sin", "tau_quad", "tau_abs"]:
        settings.append(_setting("nonlinear", "tier4_cate_form", **_cfg(TIER4_CONFIG, outcome_type=outcome_type)))

    if len(settings) != 51:
        raise RuntimeError(f"Expected 51 proxy-validation settings, got {len(settings)}")
    return settings


def _read_diagnostics(path: Path) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        raise FileNotFoundError(f"No r_phi diagnostics found at {path}")
    df = pd.read_json(path, lines=True)
    keep = [
        "regime",
        "experiment",
        "replicate",
        "seed",
        "method",
        "true_rphi2",
        "proxy_a_alignment_loss",
        "proxy_a_contrastive_term",
        "proxy_a_os_residual_term",
        "proxy_a_rct_residual_term",
        "proxy_a_bound_sum",
        "proxy_a_bound_sum_x3",
        "proxy_b_cross_source_residual",
        "proxy_b_raw_cross_source_residual",
        "proxy_b_calibrated_cross_source_residual",
        "rct_outcome_mse",
        "rct_raw_outcome_mse",
        "rct_calibrated_outcome_mse",
        "os_noise_mse",
    ]
    for col in keep:
        if col not in df.columns:
            df[col] = np.nan
    return df[keep].dropna(subset=["true_rphi2", "proxy_a_alignment_loss", "proxy_b_cross_source_residual"])


def _correlations(points: pd.DataFrame) -> pd.DataFrame:
    rows = []
    group_cols = ["method", "regime"]
    proxy_specs = [
        ("proxy_a_alignment_loss", "alignment_bound_sum"),
        ("proxy_a_contrastive_term", "alignment_contrastive"),
        ("proxy_a_os_residual_term", "alignment_os_residual"),
        ("proxy_a_rct_residual_term", "alignment_rct_residual"),
        ("proxy_b_cross_source_residual", "raw_cross_source_residual"),
        ("proxy_b_calibrated_cross_source_residual", "calibrated_cross_source_residual"),
    ]
    for keys, group in points.groupby(group_cols, dropna=False):
        method, regime = keys
        for proxy_col, label in proxy_specs:
            d = group[["true_rphi2", proxy_col]].replace([np.inf, -np.inf], np.nan).dropna()
            rows.append(
                {
                    "method": method,
                    "regime": regime,
                    "proxy": label,
                    "n": int(d.shape[0]),
                    "pearson": float(d["true_rphi2"].corr(d[proxy_col], method="pearson")) if d.shape[0] >= 3 else np.nan,
                    "spearman": float(d["true_rphi2"].corr(d[proxy_col], method="spearman")) if d.shape[0] >= 3 else np.nan,
                }
            )
    for proxy_col, label in proxy_specs:
        d = points[["true_rphi2", proxy_col]].replace([np.inf, -np.inf], np.nan).dropna()
        rows.append(
            {
                "method": "all",
                "regime": "all",
                "proxy": label,
                "n": int(d.shape[0]),
                "pearson": float(d["true_rphi2"].corr(d[proxy_col], method="pearson")) if d.shape[0] >= 3 else np.nan,
                "spearman": float(d["true_rphi2"].corr(d[proxy_col], method="spearman")) if d.shape[0] >= 3 else np.nan,
            }
        )
    return pd.DataFrame(rows)


def _plot(points: pd.DataFrame, corr: pd.DataFrame) -> Path:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    ANON_DIR.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.0))
    panels = [
        ("proxy_a_alignment_loss", "Proxy A: bound component sum", "alignment_bound_sum"),
        ("proxy_b_cross_source_residual", "Proxy B: raw cross-source residual", "raw_cross_source_residual"),
    ]
    colors = {"CALM-Lin": "#2ca02c", "CALM-NN": "#006400"}

    for ax, (proxy_col, title, proxy_label) in zip(axes, panels):
        for method, d in points.groupby("method"):
            ax.scatter(
                d["true_rphi2"],
                d[proxy_col],
                s=18,
                alpha=0.55,
                label=method,
                color=colors.get(method),
                edgecolors="none",
            )
        c = corr[(corr["method"] == "all") & (corr["regime"] == "all") & (corr["proxy"] == proxy_label)]
        if not c.empty:
            row = c.iloc[0]
            ax.text(
                0.03,
                0.97,
                f"Pearson {row['pearson']:.2f}\nSpearman {row['spearman']:.2f}",
                transform=ax.transAxes,
                va="top",
                ha="left",
                fontsize=9,
            )
        ax.set_title(title)
        ax.set_xlabel(r"Oracle $r_\phi^2$")
        ax.grid(True, alpha=0.25)
    axes[0].set_ylabel("Observable proxy")
    axes[1].legend(loc="best", frameon=False)
    fig.tight_layout()

    neutral_path = FIG_DIR / "fig3_rphi_proxy.pdf"
    legacy_path = FIG_DIR / "rphi_proxy.pdf"
    fig.savefig(neutral_path, bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig3_rphi_proxy.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    if legacy_path != neutral_path:
        shutil.copy2(neutral_path, legacy_path)
    shutil.copy2(neutral_path, ANON_DIR / neutral_path.name)
    _strip_pdf_metadata(ANON_DIR / neutral_path.name)
    return neutral_path


def _strip_pdf_metadata(path: Path) -> None:
    if shutil.which("exiftool") is None:
        print(f"[warn] exiftool not found; PDF metadata not stripped for {path}")
        return
    subprocess.run(["exiftool", "-all=", "-overwrite_original", str(path)], check=False)


if __name__ == "__main__":
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    ANON_DIR.mkdir(parents=True, exist_ok=True)

    n_reps = int(os.environ.get("N_REPS", "20"))
    settings = build_51_setting_suite()

    os.environ.setdefault("METHOD_FILTER", "CALM-Lin,CALM-NN")
    os.environ.setdefault("CALM_RPHI_DIAG", "1")
    os.environ["CALM_DIAG_DIR"] = str(TABLE_DIR)
    os.environ["CALM_DIAG_FILE"] = "rphi_proxy_points.jsonl"

    diag_path = TABLE_DIR / "rphi_proxy_points.jsonl"
    if os.environ.get("SKIP_RUN", "0").strip().lower() not in ("1", "true", "yes"):
        if diag_path.exists():
            diag_path.unlink()
        method_count = len([m for m in os.environ["METHOD_FILTER"].split(",") if m.strip()])
        run_experiment(
            setting_name="proxy_setting",
            setting_values=settings,
            base_config={},
            output_csv=TABLE_DIR / "rphi_proxy_replicates.csv",
            expected_rows=len(settings) * method_count * n_reps,
            n_replicates=n_reps,
        )

    points = _read_diagnostics(diag_path)
    points.to_csv(TABLE_DIR / "rphi_proxy_points.csv", index=False)
    corr = _correlations(points)
    corr.to_csv(TABLE_DIR / "rphi_proxy.csv", index=False)
    fig_path = _plot(points, corr)
    print(f"Saved {TABLE_DIR / 'rphi_proxy.csv'}")
    print(f"Saved {fig_path}")
