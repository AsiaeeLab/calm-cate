"""Greenlight Plus Study + EHR loader for the CALM real-data analyses."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

from .realdata_common import _encode_block_pair, build_paired_split


GPS_CLEAN_DIR = Path(os.environ.get("GPS_CLEAN_DIR", "./data/gps_clean"))

Z_COLUMNS = ("site", "sex", "race_ethnicity", "language", "wflz_baseline")
U_COLUMNS = ("birth_weight", "education", "income", "food_security", "health_literacy")
V_COLUMNS = ("insurance_binary",)
EHR_SITES = ("Duke", "UNC", "Vanderbilt")


def _read_rds(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"GPS data file not found: {path}")
    try:
        import pyreadr
    except Exception as e:  # pragma: no cover
        raise ImportError("pyreadr is required to read GPS .rds files") from e
    out = pyreadr.read_r(str(path))
    if not out:
        raise ValueError(f"No object found in {path}")
    return next(iter(out.values()))


def _normalize_sex(x: pd.Series) -> pd.Series:
    out = x.astype("string")
    out = out.replace({"M": "Male", "F": "Female"})
    return out


def _normalize_race(x: pd.Series) -> pd.Series:
    out = x.astype("string")
    return out.replace(
        {
            "Non-Hispanic White": "White, non-Hispanic",
            "Non-Hispanic Black": "Black, non-Hispanic",
            "Non-Hispanic Other": "Other, non-Hispanic",
        }
    )


def _normalize_insurance(x: pd.Series) -> pd.Series:
    out = x.astype("string").fillna("Unknown/Unavailable")
    out = out.mask(out.str.strip().eq(""), "Unknown/Unavailable")
    out = out.mask(out.str.contains("Unavailable|Blank|None", regex=True, na=False), "Unknown/Unavailable")
    return out


def _insurance_binary(x: pd.Series) -> pd.Series:
    normalized = _normalize_insurance(x)
    return np.where(normalized.eq("Unknown/Unavailable"), "uninsured_unavailable", "insured")


def _clean_gps(df: pd.DataFrame, *, source: str, outcome: str, restrict_sites: tuple[str, ...] | None) -> pd.DataFrame:
    df = df.copy()
    expected = set(Z_COLUMNS) | {"insurance", outcome}
    if source == "rct":
        expected |= set(U_COLUMNS) | {"treatment"}
    missing = sorted(expected - set(df.columns))
    if missing:
        raise KeyError(f"GPS {source} file is missing protocol columns: {missing}. Actual columns: {list(df.columns)}")

    df["site"] = df["site"].astype("string")
    df["sex"] = _normalize_sex(df["sex"])
    df["race_ethnicity"] = _normalize_race(df["race_ethnicity"])
    df["language"] = df["language"].astype("string")
    df["insurance_binary"] = _insurance_binary(df["insurance"])
    df["Y"] = pd.to_numeric(df[outcome], errors="coerce")
    df["A"] = 0
    if source == "rct":
        df["A"] = np.where(df["treatment"].astype("string").eq("Clinic + Digital Intervention"), 1, 0)

    for col in ("wflz_baseline", "birth_weight"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    if restrict_sites is not None:
        df = df[df["site"].isin(restrict_sites)].copy()

    required = [*Z_COLUMNS, "insurance_binary", "Y"]
    if source == "rct":
        required.extend(U_COLUMNS)

    keep = (
        df[required].notna().all(axis=1)
        & np.isfinite(df["Y"])
        & np.isfinite(pd.to_numeric(df["wflz_baseline"], errors="coerce"))
        & df["Y"].between(-5, 5)
        & pd.to_numeric(df["wflz_baseline"], errors="coerce").between(-5, 5)
    )
    return df.loc[keep].reset_index(drop=True)


def load_frames(
    *,
    clean_dir: str | Path | None = None,
    outcome: str = "wflz_24m",
    restrict_rct_to_ehr_sites: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Return cleaned GPS RCT/EHR frames plus sample-count metadata."""
    root = Path(clean_dir).expanduser() if clean_dir is not None else GPS_CLEAN_DIR
    rct_raw = _read_rds(root / "cate_rct_cross_sectional_data.rds")
    ehr_raw = _read_rds(root / "cate_ehr_cross_sectional_data.rds")

    rct = _clean_gps(
        rct_raw,
        source="rct",
        outcome=outcome,
        restrict_sites=EHR_SITES if restrict_rct_to_ehr_sites else None,
    )
    ehr = _clean_gps(ehr_raw, source="ehr", outcome=outcome, restrict_sites=EHR_SITES)

    meta = {
        "raw_rct_n": int(rct_raw.shape[0]),
        "raw_ehr_n": int(ehr_raw.shape[0]),
        "rct_n": int(rct.shape[0]),
        "ehr_n": int(ehr.shape[0]),
        "outcome": outcome,
        "restrict_rct_to_ehr_sites": bool(restrict_rct_to_ehr_sites),
        "jasa_reference_mean_width": {"MR-OSCAR": 0.831, "SR-OSCAR": 0.872, "R-OSCAR": 0.909, "RACER": 1.030},
        "jasa_reference_mean_radius": {"MR-OSCAR": 0.178, "SR-OSCAR": 0.195, "R-OSCAR": 0.217, "RACER": 0.283},
    }
    return rct, ehr, meta


def load_calm_split(
    *,
    clean_dir: str | Path | None = None,
    outcome: str = "wflz_24m",
    restrict_rct_to_ehr_sites: bool = True,
    return_meta: bool = False,
) -> tuple[dict, dict] | tuple[dict, dict, dict]:
    """Build the CALM split: RCT observes (Z,U); EHR controls observe (Z,V)."""
    rct, ehr, meta = load_frames(
        clean_dir=clean_dir,
        outcome=outcome,
        restrict_rct_to_ehr_sites=restrict_rct_to_ehr_sites,
    )
    rct_dict, os_dict = build_paired_split(
        rct,
        ehr,
        z_columns=Z_COLUMNS,
        u_columns=U_COLUMNS,
        v_columns=V_COLUMNS,
        rct_treatment_column="A",
        rct_outcome_column="Y",
        os_treatment_column="A",
        os_outcome_column="Y",
    )

    V_hidden, _, v_names = _encode_block_pair(rct, ehr, V_COLUMNS)
    rct_dict["V_hidden"] = V_hidden
    rct_dict["feature_names"]["V_hidden"] = v_names
    rct_dict["record_id"] = rct["record_id"].to_numpy() if "record_id" in rct.columns else np.arange(rct.shape[0])
    os_dict["record_id"] = ehr["record_id"].to_numpy() if "record_id" in ehr.columns else np.arange(ehr.shape[0])

    if return_meta:
        return rct_dict, os_dict, meta
    return rct_dict, os_dict
