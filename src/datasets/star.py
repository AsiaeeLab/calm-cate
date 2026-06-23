"""Tennessee STAR semi-real loader with constructed CALM covariate mismatch."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import StratifiedKFold

from .realdata_common import _encode_block_pair, build_paired_split


STAR_PATH = Path(
    os.environ.get("STAR_DATA_CSV", "./data/STAR_Students.csv")
)

Z_COLUMNS = ("gender", "race", "birthyear", "g1freelunch")
U_COLUMNS = ("birthmonth", "birthday", "g1tchid")
V_COLUMNS = ("gkfreelunch",)
ALL_COVARIATES = (*Z_COLUMNS, *U_COLUMNS, *V_COLUMNS)
RF_TRUTH_COLUMNS = ALL_COVARIATES


def _env_int(name: str, default: int) -> int:
    val = os.environ.get(name)
    if val is None or val.strip() == "":
        return int(default)
    return int(val)


def load_star_dataframe(path: str | Path | None = None) -> pd.DataFrame:
    path = Path(path).expanduser() if path is not None else STAR_PATH
    if not path.exists():
        raise FileNotFoundError(f"STAR data file not found: {path}")
    df = pd.read_csv(path)
    required = {
        "g1classtype",
        "g1surban",
        "g1treadss",
        "g1tmathss",
        "g1tlistss",
        *ALL_COVARIATES,
    }
    missing = sorted(required - set(df.columns))
    if missing:
        raise KeyError(f"STAR file missing protocol columns: {missing}. Actual columns: {list(df.columns)}")

    df = df[df["g1classtype"].isin([1, 2])].copy()
    df["A"] = np.where(df["g1classtype"].eq(2), 0, 1)
    df["Y"] = df[["g1treadss", "g1tmathss", "g1tlistss"]].mean(axis=1)
    df = df[df["Y"].notna()].copy()

    for col in ALL_COVARIATES:
        values = df[col].astype("object")
        values[pd.isna(values)] = "missing"
        df[col] = values.astype(str)

    seed = _env_int("STAR_RF_TRUTH_SEED", 20260427)
    n_estimators = _env_int("STAR_RF_N_ESTIMATORS", 500)
    min_samples_leaf = _env_int("STAR_RF_MIN_SAMPLES_LEAF", 10)
    max_depth_raw = os.environ.get("STAR_RF_MAX_DEPTH", "").strip()
    max_depth = None if max_depth_raw == "" else int(max_depth_raw)
    n_jobs = _env_int("STAR_RF_N_JOBS", max(1, min(10, os.cpu_count() or 1)))
    tau_frame = _cached_rf_tau_true(str(path.resolve()), seed, n_estimators, min_samples_leaf, max_depth, n_jobs)
    df = df.merge(tau_frame, on="stdntid", how="left", validate="one_to_one")
    if df["tau_true_rf"].isna().any():
        missing = int(df["tau_true_rf"].isna().sum())
        raise ValueError(f"Missing RF CATE ground truth for {missing} STAR rows")
    return df.reset_index(drop=True)


@lru_cache(maxsize=8)
def _cached_rf_tau_true(
    path_str: str,
    seed: int,
    n_estimators: int,
    min_samples_leaf: int,
    max_depth: int | None,
    n_jobs: int,
) -> pd.DataFrame:
    path = Path(path_str)
    cache_dir = Path(os.environ.get("STAR_RF_CACHE_DIR", Path(__file__).resolve().parents[2] / "results" / "cache"))
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / (
        f"star_tau_true_rf_seed{seed}_trees{n_estimators}_leaf{min_samples_leaf}_"
        f"depth{max_depth if max_depth is not None else 'none'}.csv"
    )
    if cache_path.exists():
        return pd.read_csv(cache_path)

    raw = pd.read_csv(path)
    required = {"stdntid", "g1classtype", "g1treadss", "g1tmathss", "g1tlistss", *RF_TRUTH_COLUMNS}
    missing = sorted(required - set(raw.columns))
    if missing:
        raise KeyError(f"STAR file missing columns for RF ground truth: {missing}")

    df = raw[raw["g1classtype"].isin([1, 2])].copy()
    df["A"] = np.where(df["g1classtype"].eq(2), 0, 1)
    df["Y"] = df[["g1treadss", "g1tmathss", "g1tlistss"]].mean(axis=1)
    df = df[df["Y"].notna()].copy().reset_index(drop=True)
    for col in RF_TRUTH_COLUMNS:
        values = df[col].astype("object")
        values[pd.isna(values)] = "missing"
        df[col] = values.astype(str)

    # RF ground-truth construction for the semi-real STAR analysis:
    # 5-fold cross-fitted T-learner on the full first-grade STAR cohort.
    # Hyperparameters follow the return prompt defaults:
    # n_estimators=500, max_depth=None, min_samples_leaf=10, fixed random seed.
    X = pd.get_dummies(df.loc[:, RF_TRUTH_COLUMNS], dummy_na=False, drop_first=False).to_numpy(dtype=np.float32)
    A = df["A"].to_numpy(dtype=int)
    Y = df["Y"].to_numpy(dtype=float)

    tau = np.zeros(df.shape[0], dtype=float)
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    for fold_idx, (tr, va) in enumerate(splitter.split(X, A)):
        mu_hat = {}
        for arm in (0, 1):
            idx = tr[A[tr] == arm]
            if idx.shape[0] < 10:
                mu_hat[arm] = np.full(va.shape[0], float(np.mean(Y[idx])) if idx.shape[0] else float(np.mean(Y)))
                continue
            model = RandomForestRegressor(
                n_estimators=n_estimators,
                max_depth=max_depth,
                min_samples_leaf=min_samples_leaf,
                random_state=seed + 100 * fold_idx + arm,
                n_jobs=n_jobs,
            )
            model.fit(X[idx], Y[idx])
            mu_hat[arm] = model.predict(X[va])
        tau[va] = np.asarray(mu_hat[1], dtype=float) - np.asarray(mu_hat[0], dtype=float)

    out = pd.DataFrame({"stdntid": df["stdntid"].to_numpy(), "tau_true_rf": tau})
    tmp = cache_path.with_suffix(".tmp.csv")
    out.to_csv(tmp, index=False)
    tmp.replace(cache_path)
    return out


def create_star_sources(df: pd.DataFrame, *, q: float, seed: int) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Replicate the Kallus/JMLR selection-on-outcome RCT/OS construction."""
    rng = np.random.default_rng(seed)
    rural_innercity = df[df["g1surban"].isin([1, 3])].copy()
    urban_suburban = df[df["g1surban"].isin([2, 4])].copy()

    rural_innercity["rct"] = rng.binomial(1, float(q), size=rural_innercity.shape[0])
    rural_median = float(rural_innercity["Y"].median())
    urban_median = float(urban_suburban["Y"].median())

    rural_innercity["os"] = np.where((rural_innercity["rct"].eq(0)) & (rural_innercity["A"].eq(0)), 1, 0)
    rural_innercity["os"] = np.where(
        (rural_innercity["rct"].eq(0)) & (rural_innercity["A"].eq(1)) & (rural_innercity["Y"] < rural_median),
        1,
        rural_innercity["os"],
    )
    urban_suburban["rct"] = 0
    urban_suburban["os"] = np.where(urban_suburban["A"].eq(0), 1, 0)
    urban_suburban["os"] = np.where(
        (urban_suburban["A"].eq(1)) & (urban_suburban["Y"] < urban_median),
        1,
        urban_suburban["os"],
    )

    full = pd.concat([rural_innercity, urban_suburban], axis=0, ignore_index=True)
    rct = full[full["rct"].eq(1)].reset_index(drop=True)
    os_df = full[full["os"].eq(1)].reset_index(drop=True)
    meta = {
        "q": float(q),
        "seed": int(seed),
        "full_n": int(full.shape[0]),
        "rct_n": int(rct.shape[0]),
        "os_n": int(os_df.shape[0]),
        "rural_innercity_n": int(rural_innercity.shape[0]),
        "urban_suburban_n": int(urban_suburban.shape[0]),
    }
    return rct, os_df, meta


def load_calm_split(
    *,
    path: str | Path | None = None,
    q: float = 0.5,
    seed: int = 123,
    return_meta: bool = False,
) -> tuple[dict, dict] | tuple[dict, dict, dict]:
    """Return (rct_dict, os_dict) for the semi-real STAR covariate-mismatch task."""
    df = load_star_dataframe(path)
    rct, os_df, meta = create_star_sources(df, q=q, seed=seed)
    rct_dict, os_dict = build_paired_split(
        rct,
        os_df,
        z_columns=Z_COLUMNS,
        u_columns=U_COLUMNS,
        v_columns=V_COLUMNS,
        rct_treatment_column="A",
        rct_outcome_column="Y",
        os_treatment_column="A",
        os_outcome_column="Y",
    )

    V_hidden, _, v_names = _encode_block_pair(rct, os_df, V_COLUMNS)
    rct_dict["V_hidden"] = V_hidden
    rct_dict["feature_names"]["V_hidden"] = v_names
    rct_dict["tau_true"] = rct["tau_true_rf"].to_numpy(dtype=float)
    rct_dict["record_id"] = rct["stdntid"].to_numpy() if "stdntid" in rct.columns else np.arange(rct.shape[0])
    os_dict["record_id"] = os_df["stdntid"].to_numpy() if "stdntid" in os_df.columns else np.arange(os_df.shape[0])

    if return_meta:
        return rct_dict, os_dict, meta
    return rct_dict, os_dict
