# ============================================================
#  LocoIntel — etl/feature_engineering.py
#  Build ML-ready features from cleaned signal data.
#
#  Changes from original:
#  1. engineer_features() accepts optional boundary_state dict
#     — boundary rows are already prepended by ingestion.py
#     — this module just honours the _is_boundary flag
#  2. _run_per_loco() restored locoid logic unchanged
#  3. All feature formulas (rolling, delta, health, temporal)
#     are 100% identical to the original
# ============================================================

import pandas as pd
import numpy as np
import logging
from locointel.config.settings import SIGNAL_TIME_COL

logger = logging.getLogger(__name__)

ROLLING_FEATURES = {
    "thermal":    ["xtempmotor1_2","xtempmotor2_2","xtempmotor3_2",
                   "xatmp1oeltr_2","xatmp2oeltr_2"],
    "electrical": ["xu_battery","xuprim_1","xiprim_1",
                   "nsc1_xafun","nsc2_xafun"],
    "braking":    ["xadrucktr_2","xadrucksr_2","xprautobkln",
                   "mprswemgbk","mparkbkapp"],
    "traction":   ["ltedemand","lbedemand","xspeedloco"],
    "energy":     ["xenergkwh_plus","xenergkwh_minus"],
    "speed":      ["gpsspeed","xspeedloco"],
}

# Window sizes in rows (signal is sampled at ~2s → 30 rows ≈ 1 min)
ROLLING_WINDOWS = {"1min": 30, "5min": 150, "30min": 900}

DELTA_FEATURES = [
    "xu_battery","xuprim_1","xiprim_1",
    "xtempmotor1_2","xtempmotor2_2","xtempmotor3_2",
    "xatmp1oeltr_2","xatmp2oeltr_2",
    "xadrucktr_2","xadrucksr_2",
    "xenergkwh_plus","faultnum","gpsspeed",
]


# ════════════════════════════════════════════════════════════
#  MAIN ENTRY POINT
# ════════════════════════════════════════════════════════════

def engineer_features(
    df:             pd.DataFrame,
    boundary_state: dict = None,
) -> pd.DataFrame:
    """
    Build all ML features for one file chunk.

    Args:
        df:             Cleaned signal DataFrame for one file.
                        May contain rows with _is_boundary=True prepended
                        by ingestion.load_signal_file().
        boundary_state: Not used for computation here — boundary rows are
                        already in df.  Kept as a parameter so the pipeline
                        signature is explicit.  Pass the state dict from
                        ingestion.update_boundary_state() if you want to
                        log which locos have carry-forward data.

    Returns:
        DataFrame with all new feature columns added.
        _is_boundary rows are still present — caller must call
        ingestion.strip_boundary_rows(df) before writing to Parquet.

    All feature formulas are identical to the original implementation.
    """
    if boundary_state:
        n_locos_with_state = len(boundary_state)
        n_boundary_rows    = int(df["_is_boundary"].sum()) if "_is_boundary" in df.columns else 0
        logger.info(
            f"Feature engineering start | shape: {df.shape} | "
            f"boundary: {n_boundary_rows:,} rows from {n_locos_with_state} loco(s)"
        )
    else:
        logger.info(f"Feature engineering start | shape: {df.shape} | no boundary state")

    # Sort: boundary rows first within each (locoid, time) so rolling
    # windows see them before real rows of the same timestamp.
    sort_cols = ["locoid", SIGNAL_TIME_COL]
    if "_is_boundary" in df.columns:
        df = df.sort_values(sort_cols + ["_is_boundary"],
                            ascending=[True, True, False]).reset_index(drop=True)
    else:
        df = df.sort_values(sort_cols).reset_index(drop=True)

    df = _run_per_loco(df, _add_rolling_features,  "rolling")
    df = _run_per_loco(df, _add_delta_features,    "delta")
    df = _add_health_scores(df)
    df = _add_temporal_features(df)
    df = _run_per_loco(df, _add_fault_freq_group,  "fault_freq")
    df = _run_per_loco(df, _add_speed_group,       "speed")

    n_new = sum(
        1 for c in df.columns
        if any(p in c for p in [
            "_roll", "_delta", "health_", "hour_",
            "is_", "fault_rate", "speed_accel",
            "harsh_", "day_of_week",
        ])
    )
    logger.info(f"Feature engineering done | {n_new} new features | shape: {df.shape}")
    return df


# ── Safe per-loco runner (unchanged) ────────────────────────

def _run_per_loco(df: pd.DataFrame, func, label: str) -> pd.DataFrame:
    """
    Apply func per loco. Uses pd.concat to avoid DataFrame fragmentation.
    """
    locoid_backup = df["locoid"].copy()

    result = (
        df.groupby("locoid", group_keys=False, sort=False)
          .apply(func)
          .reset_index(drop=True)
    )

    if "locoid" not in result.columns or result["locoid"].dtype.kind not in ("O", "U"):
        result = pd.concat(
            [pd.Series(locoid_backup.values, name="locoid"), result],
            axis=1,
        )
        logger.debug(f"  Restored locoid after {label}")

    return result


# ════════════════════════════════════════════════════════════
#  PER-LOCO FEATURE FUNCTIONS  (all unchanged)
# ════════════════════════════════════════════════════════════

def _add_rolling_features(grp: pd.DataFrame) -> pd.DataFrame:
    """
    Rolling mean + std for each sensor group × window size.
    Boundary rows (sorted first) ensure the window is warm at the
    start of the real rows without any code change here.
    """
    new_cols = {}
    for window_name, n_rows in ROLLING_WINDOWS.items():
        for group_name, cols in ROLLING_FEATURES.items():
            valid = [c for c in cols if c in grp.columns]
            if not valid:
                continue
            roll = grp[valid].rolling(window=n_rows, min_periods=max(1, n_rows // 3))
            for stat, func in [("mean", roll.mean), ("std", roll.std)]:
                res = func()
                for c in valid:
                    new_cols[f"{c}_roll{window_name}_{stat}"] = res[c].values
    return pd.concat(
        [grp.reset_index(drop=True), pd.DataFrame(new_cols, index=grp.index)],
        axis=1,
    )


def _add_delta_features(grp: pd.DataFrame) -> pd.DataFrame:
    new_cols  = {}
    time_diff = grp[SIGNAL_TIME_COL].diff().dt.total_seconds().fillna(1).clip(lower=0.1)
    for col in DELTA_FEATURES:
        if col not in grp.columns:
            continue
        new_cols[f"{col}_delta1"] = (grp[col].diff() / time_diff).values
        new_cols[f"{col}_delta5"] = (
            grp[col].diff(5) / time_diff.rolling(5).sum().fillna(1)
        ).values
    return pd.concat(
        [grp.reset_index(drop=True), pd.DataFrame(new_cols, index=grp.index)],
        axis=1,
    )


def _add_fault_freq_group(grp: pd.DataFrame) -> pd.DataFrame:
    if "faultnum" not in grp.columns:
        return grp
    new_cols = {}
    inc      = (grp["faultnum"].diff() > 0).astype(int)
    for name, n in ROLLING_WINDOWS.items():
        new_cols[f"fault_rate_{name}"] = inc.rolling(n, min_periods=1).sum().values
    new_cols["faultnum_deviation"] = (
        grp["faultnum"] - grp["faultnum"].rolling(900, min_periods=1).mean()
    ).values
    return pd.concat(
        [grp.reset_index(drop=True), pd.DataFrame(new_cols, index=grp.index)],
        axis=1,
    )


def _add_speed_group(grp: pd.DataFrame) -> pd.DataFrame:
    if "gpsspeed" not in grp.columns:
        return grp
    new_cols  = {}
    speed     = grp["gpsspeed"].fillna(0).astype(float)
    time_diff = grp[SIGNAL_TIME_COL].diff().dt.total_seconds().fillna(1).clip(lower=0.1)
    accel     = speed.diff() / time_diff

    new_cols["speed_accel"]       = accel.values
    new_cols["is_stopped"]        = (speed < 2).astype(int).values
    new_cols["speed_deviation"]   = (speed - speed.rolling(150, min_periods=1).mean()).values
    new_cols["harsh_brake_event"] = (accel < -0.5).astype(int).values

    if "ltedemand" in grp.columns:
        new_cols["is_coasting"] = (
            (speed > 10) & (grp["ltedemand"].abs() < 5)
        ).astype(int).values

    return pd.concat(
        [grp.reset_index(drop=True), pd.DataFrame(new_cols, index=grp.index)],
        axis=1,
    )


# ════════════════════════════════════════════════════════════
#  WHOLE-DF FEATURE FUNCTIONS  (unchanged)
# ════════════════════════════════════════════════════════════

def _add_health_scores(df: pd.DataFrame) -> pd.DataFrame:
    new_cols = {}

    motor_cols = [c for c in ["xtempmotor1_2","xtempmotor2_2","xtempmotor3_2"]
                  if c in df.columns]
    new_cols["health_thermal"] = (
        np.clip(100 - (df[motor_cols].max(axis=1).fillna(25) - 70).clip(lower=0) * 2, 0, 100)
        if motor_cols else np.full(len(df), 100.0)
    )

    tr_cols = [c for c in ["xatmp1oeltr_2","xatmp2oeltr_2"] if c in df.columns]
    new_cols["health_transformer"] = (
        np.clip(100 - (df[tr_cols].max(axis=1).fillna(25) - 60).clip(lower=0) * 2.5, 0, 100)
        if tr_cols else np.full(len(df), 100.0)
    )

    if "xu_battery" in df.columns:
        batt = df["xu_battery"].fillna(110)
        new_cols["health_electrical"] = np.clip(
            100 - ((batt < 100) * 50 + (batt > 125) * 30 + ((batt < 105) & (batt >= 100)) * 20),
            0, 100,
        )
    else:
        new_cols["health_electrical"] = np.full(len(df), 100.0)

    brk_pen = np.zeros(len(df))
    for col, wt in [("mprswemgbk", 40), ("mparkbkapp", 20), ("bresvigpebk", 30)]:
        if col in df.columns:
            brk_pen += df[col].fillna(0).values * wt
    new_cols["health_braking"] = np.clip(100 - brk_pen, 0, 100)

    new_cols["health_score"] = (
        new_cols["health_thermal"]     * 0.30 +
        new_cols["health_electrical"]  * 0.25 +
        new_cols["health_braking"]     * 0.25 +
        new_cols["health_transformer"] * 0.20
    ).round(2)

    return pd.concat([df, pd.DataFrame(new_cols, index=df.index)], axis=1)


def _add_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    dt       = df[SIGNAL_TIME_COL]
    new_cols = {
        "hour_of_day":    dt.dt.hour.values,
        "minute_of_hour": dt.dt.minute.values,
        "day_of_week":    dt.dt.dayofweek.values,
        "is_night_shift": ((dt.dt.hour >= 22) | (dt.dt.hour < 6)).astype(int).values,
        "hour_sin":       np.sin(2 * np.pi * dt.dt.hour / 24),
        "hour_cos":       np.cos(2 * np.pi * dt.dt.hour / 24),
    }
    return pd.concat([df, pd.DataFrame(new_cols, index=df.index)], axis=1)