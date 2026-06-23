"""Shared utilities for real-data-anchored CALM covariate splits.

The real-world data are not bundled with the repository.  These helpers provide a
small, explicit contract for converting a local tabular extract into the two
source dictionaries used by the CALM methods:

    RCT: observed (Z, U), optional hidden V for semi-synthetic evaluation
    OS:  observed (Z, V)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class CalmSplitSpec:
    """Column specification for a single-table real-data CALM split."""

    z_columns: tuple[str, ...]
    u_columns: tuple[str, ...]
    v_columns: tuple[str, ...]
    treatment_column: str
    outcome_column: str
    source_column: str | None = None
    rct_source_values: tuple[object, ...] = ()
    os_source_values: tuple[object, ...] = ()


def read_table(path: str | Path) -> pd.DataFrame:
    """Read a local tabular file by extension."""
    path = Path(path).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {path}")

    suffixes = "".join(path.suffixes).lower()
    if suffixes.endswith(".csv") or suffixes.endswith(".csv.gz"):
        return pd.read_csv(path)
    if suffixes.endswith(".tsv") or suffixes.endswith(".tsv.gz"):
        return pd.read_csv(path, sep="\t")
    if suffixes.endswith(".parquet"):
        return pd.read_parquet(path)
    if suffixes.endswith(".feather"):
        return pd.read_feather(path)
    if suffixes.endswith(".dta"):
        return pd.read_stata(path)
    raise ValueError(f"Unsupported data format for {path}; use csv/tsv/parquet/feather/dta")


def first_present(columns: Iterable[str], df: pd.DataFrame, *, label: str) -> str:
    """Return the first candidate column present in df, or raise clearly."""
    for col in columns:
        if col in df.columns:
            return col
    candidates = ", ".join(columns)
    raise KeyError(f"No {label} column found. Tried: {candidates}")


def present_columns(columns: Iterable[str], df: pd.DataFrame, *, label: str) -> tuple[str, ...]:
    """Return requested columns present in df; require at least one."""
    found = tuple(col for col in columns if col in df.columns)
    if not found:
        candidates = ", ".join(columns)
        raise KeyError(f"No {label} columns found. Tried: {candidates}")
    return found


def _encode_block(df: pd.DataFrame, columns: Iterable[str]) -> tuple[np.ndarray, tuple[str, ...]]:
    """Numeric/dummy encode a feature block while preserving row order."""
    cols = tuple(columns)
    if not cols:
        return np.zeros((df.shape[0], 0), dtype=float), ()
    block = pd.get_dummies(df.loc[:, cols], dummy_na=False, drop_first=False)
    block = block.apply(pd.to_numeric, errors="coerce")
    block = block.fillna(block.mean(numeric_only=True)).fillna(0.0)
    return block.to_numpy(dtype=float), tuple(str(c) for c in block.columns)


def _encode_block_pair(
    left: pd.DataFrame,
    right: pd.DataFrame,
    columns: Iterable[str],
) -> tuple[np.ndarray, np.ndarray, tuple[str, ...]]:
    """Encode a feature block jointly so two sources have the same dummy columns."""
    cols = tuple(columns)
    if not cols:
        return np.zeros((left.shape[0], 0), dtype=float), np.zeros((right.shape[0], 0), dtype=float), ()

    stacked = pd.concat(
        [left.loc[:, cols].assign(__source__="left"), right.loc[:, cols].assign(__source__="right")],
        axis=0,
        ignore_index=True,
    )
    source = stacked.pop("__source__").to_numpy()
    encoded = pd.get_dummies(stacked, dummy_na=False, drop_first=False)
    encoded = encoded.apply(pd.to_numeric, errors="coerce")
    encoded = encoded.fillna(encoded.mean(numeric_only=True)).fillna(0.0)

    arr = encoded.to_numpy(dtype=float)
    return arr[source == "left"], arr[source == "right"], tuple(str(c) for c in encoded.columns)


def _coerce_vector(df: pd.DataFrame, column: str, *, label: str) -> np.ndarray:
    values = pd.to_numeric(df[column], errors="coerce")
    if values.isna().any():
        bad = int(values.isna().sum())
        raise ValueError(f"{label} column {column!r} has {bad} non-numeric/missing values after filtering")
    return values.to_numpy(dtype=float)


def _coerce_treatment(df: pd.DataFrame, column: str, *, label: str) -> np.ndarray:
    """Coerce a binary treatment column to the method convention {-1, +1}."""
    raw = df[column]
    values = pd.to_numeric(raw, errors="coerce")
    if values.isna().any():
        codes, uniques = pd.factorize(raw, sort=True)
        if len(uniques) != 2:
            raise ValueError(f"{label} column {column!r} must be binary; found values {list(uniques)}")
        values = pd.Series(codes, index=raw.index, dtype=float)

    arr = values.to_numpy(dtype=float)
    uniques = np.unique(arr[np.isfinite(arr)])
    if uniques.size == 1:
        val = float(uniques[0])
        if np.isclose(val, -1.0) or np.isclose(val, 0.0):
            return np.full(arr.shape[0], -1.0, dtype=float)
        if np.isclose(val, 1.0):
            return np.full(arr.shape[0], 1.0, dtype=float)
        raise ValueError(f"{label} column {column!r} has one unsupported value: {val}")
    if uniques.size != 2:
        raise ValueError(f"{label} column {column!r} must be binary; found values {uniques.tolist()}")

    if set(np.round(uniques, 12)) == {-1.0, 1.0}:
        return arr
    if set(np.round(uniques, 12)) == {0.0, 1.0}:
        return 2.0 * arr - 1.0

    lo, hi = float(np.min(uniques)), float(np.max(uniques))
    return np.where(arr == hi, 1.0, -1.0)


def _drop_missing(df: pd.DataFrame, required: Iterable[str]) -> pd.DataFrame:
    required_cols = [col for col in required if col in df.columns]
    return df.dropna(subset=required_cols).reset_index(drop=True)


def build_single_table_split(
    df: pd.DataFrame,
    spec: CalmSplitSpec,
    *,
    seed: int = 0,
    rct_fraction: float = 0.35,
) -> tuple[dict, dict]:
    """Build (rct_dict, os_dict) from one table using source labels or a random split."""
    required = [
        *spec.z_columns,
        *spec.u_columns,
        *spec.v_columns,
        spec.treatment_column,
        spec.outcome_column,
    ]
    if spec.source_column is not None:
        required.append(spec.source_column)
    df = _drop_missing(df, required)

    if spec.source_column is not None and spec.rct_source_values and spec.os_source_values:
        source = df[spec.source_column]
        rct_mask = source.isin(spec.rct_source_values).to_numpy()
        os_mask = source.isin(spec.os_source_values).to_numpy()
        rct_df = df.loc[rct_mask].reset_index(drop=True)
        os_df = df.loc[os_mask].reset_index(drop=True)
    else:
        rng = np.random.default_rng(seed)
        idx = rng.permutation(df.shape[0])
        n_rct = int(round(float(rct_fraction) * df.shape[0]))
        n_rct = min(max(n_rct, 1), df.shape[0] - 1)
        rct_idx = idx[:n_rct]
        os_idx = idx[n_rct:]
        rct_df = df.iloc[rct_idx].reset_index(drop=True)
        os_df = df.iloc[os_idx].reset_index(drop=True)

    return build_paired_split(
        rct_df,
        os_df,
        z_columns=spec.z_columns,
        u_columns=spec.u_columns,
        v_columns=spec.v_columns,
        rct_treatment_column=spec.treatment_column,
        rct_outcome_column=spec.outcome_column,
        os_treatment_column=spec.treatment_column,
        os_outcome_column=spec.outcome_column,
    )


def build_paired_split(
    rct_df: pd.DataFrame,
    os_df: pd.DataFrame,
    *,
    z_columns: Iterable[str],
    u_columns: Iterable[str],
    v_columns: Iterable[str],
    rct_treatment_column: str,
    rct_outcome_column: str,
    os_treatment_column: str,
    os_outcome_column: str,
) -> tuple[dict, dict]:
    """Build (rct_dict, os_dict) from already separated RCT and OS tables."""
    z_cols = tuple(z_columns)
    u_cols = tuple(u_columns)
    v_cols = tuple(v_columns)

    rct_required = [*z_cols, *u_cols, rct_treatment_column, rct_outcome_column]
    os_required = [*z_cols, *v_cols, os_treatment_column, os_outcome_column]
    rct_df = _drop_missing(rct_df, rct_required)
    os_df = _drop_missing(os_df, os_required)

    Z_rct, Z_os, z_names = _encode_block_pair(rct_df, os_df, z_cols)
    U_rct, u_names = _encode_block(rct_df, u_cols)
    V_os, v_names = _encode_block(os_df, v_cols)

    A_rct = _coerce_treatment(rct_df, rct_treatment_column, label="RCT treatment")
    Y_rct = _coerce_vector(rct_df, rct_outcome_column, label="RCT outcome")
    A_os = _coerce_treatment(os_df, os_treatment_column, label="OS treatment")
    Y_os = _coerce_vector(os_df, os_outcome_column, label="OS outcome")

    rct_dict = {
        "X": np.hstack([U_rct, Z_rct]),
        "U": U_rct,
        "Z": Z_rct,
        "A": A_rct,
        "Y": Y_rct,
        "feature_names": {"U": u_names, "Z": z_names, "X": (*u_names, *z_names)},
    }
    os_dict = {
        "X": np.hstack([Z_os, V_os]),
        "Z": Z_os,
        "V": V_os,
        "A": A_os,
        "Y": Y_os,
        "feature_names": {"Z": z_names, "V": v_names, "X": (*z_names, *v_names)},
    }
    return rct_dict, os_dict
