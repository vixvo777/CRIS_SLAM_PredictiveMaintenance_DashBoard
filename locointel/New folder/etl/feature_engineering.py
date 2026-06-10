# ============================================================
#  LocoIntel — etl/feature_engineering.py
#  Build ML-ready features from cleaned signal data.
# ============================================================

import pandas as pd
import numpy as np
import logging
from config.settings import SIGNAL_TIME_COL   # "devicetime"

logger = logging.getLogger(__name__)

ROLLING_FEATURES = {
    "thermal":    ["xtempmotor1_2","xtempmotor2_2","xtempmotor3_2","xatmp1oeltr_2","xatmp2oeltr_2"],
    "electrical": ["xu_battery","xuprim_1","xiprim_1","nsc1_xafun","nsc2_xafun"],
    "braking":    ["xadrucktr_2","xadrucksr_2","xprautobkln","mprswemgbk","mparkbkapp"],
    "traction":   ["ltedemand","lbedemand","xspeedloco"],
    "energy":     ["xenergkwh_plus","xenergkwh_minus"],
    "speed":      ["gpsspeed","xspeedloco"],
}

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

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Full feature engineering pipeline.
    Safe against locoid being dropped by groupby.apply().
    """
    logger.info(f"Feature engineering start | shape: {df.shape}")

    # Sort using the unified timestamp column (devicetime)
    df = df.sort_values(["locoid", SIGNAL_TIME_COL]).reset_index(drop=True)

    df = _run_per_loco(df, _add_rolling_features,  "rolling features")
    df = _run_per_loco(df, _add_delta_features,     "delta features")
    df = _add_health_scores(df)
    df = _add_temporal_features(df)
    df = _run_per_loco(df, _add_fault_freq_group,  "fault frequency")
    df = _run_per_loco(df, _add_speed_group,       "speed features")

    feat_cols = [c for c in df.columns
                 if any(p in c for p in ["_roll","_delta","health_","hour_",
                                          "is_","fault_rate","speed_accel",
                                          "harsh_","day_of_week"])]
    logger.info(f"Feature engineering done | {len(feat_cols)} new features | shape: {df.shape}")
    return df


# ── Safe groupby helper ──────────────────────────────────────

def _run_per_loco(df: pd.DataFrame, func, label: str) -> pd.DataFrame:
    """
    Apply func per loco group, safely restoring locoid afterward.
    Avoids the pandas groupby.apply() bug where locoid becomes the index.
    """
    locoid_backup = df["locoid"].copy()

    result = (
        df.groupby("locoid", group_keys=False, sort=False)
          .apply(func)
          .reset_index(drop=True)
    )

    # Restore locoid if it was dropped or became int index
    if "locoid" not in result.columns or result["locoid"].dtype.kind not in ("O", "U"):
        result.insert(0, "locoid", locoid_backup.values)
        logger.debug(f"  Restored locoid after {label}")

    return result


# ════════════════════════════════════════════════════════════
#  FEATURE FUNCTIONS (applied per loco group)
# ════════════════════════════════════════════════════════════

def _add_rolling_features(grp: pd.DataFrame) -> pd.DataFrame:
    for window_name, n_rows in ROLLING_WINDOWS.items():
        for group_name, cols in ROLLING_FEATURES.items():
            valid = [c for c in cols if c in grp.columns]
            if not valid:
                continue
            roll = grp[valid].rolling(window=n_rows, min_periods=max(1, n_rows // 3))
            for stat, func in [("mean", roll.mean), ("std", roll.std)]:
                res = func()
                res.columns = [f"{c}_roll{window_name}_{stat}" for c in valid]
                grp = pd.concat([grp, res], axis=1)
    return grp


def _add_delta_features(grp: pd.DataFrame) -> pd.DataFrame:
    time_diff = grp[SIGNAL_TIME_COL].diff().dt.total_seconds().fillna(1).clip(lower=0.1)
    for col in DELTA_FEATURES:
        if col not in grp.columns:
            continue
        grp[f"{col}_delta1"] = grp[col].diff() / time_diff
        grp[f"{col}_delta5"] = grp[col].diff(5) / time_diff.rolling(5).sum().fillna(1)
    return grp


def _add_fault_freq_group(grp: pd.DataFrame) -> pd.DataFrame:
    if "faultnum" not in grp.columns:
        return grp
    inc = (grp["faultnum"].diff() > 0).astype(int)
    for name, n in ROLLING_WINDOWS.items():
        grp[f"fault_rate_{name}"] = inc.rolling(n, min_periods=1).sum()
    grp["faultnum_deviation"] = grp["faultnum"] - grp["faultnum"].rolling(900, min_periods=1).mean()
    return grp


def _add_speed_group(grp: pd.DataFrame) -> pd.DataFrame:
    if "gpsspeed" not in grp.columns:
        return grp
    speed     = grp["gpsspeed"].fillna(0).astype(float)
    time_diff = grp[SIGNAL_TIME_COL].diff().dt.total_seconds().fillna(1).clip(lower=0.1)
    grp["speed_accel"]      = speed.diff() / time_diff
    grp["is_stopped"]       = (speed < 2).astype(int)
    grp["speed_deviation"]  = speed - speed.rolling(150, min_periods=1).mean()
    grp["harsh_brake_event"]= (grp["speed_accel"] < -0.5).astype(int)
    if "ltedemand" in grp.columns:
        grp["is_coasting"]  = ((speed > 10) & (grp["ltedemand"].abs() < 5)).astype(int)
    return grp


# ════════════════════════════════════════════════════════════
#  WHOLE-DF FEATURE FUNCTIONS
# ════════════════════════════════════════════════════════════

def _add_health_scores(df: pd.DataFrame) -> pd.DataFrame:
    motor_cols = [c for c in ["xtempmotor1_2","xtempmotor2_2","xtempmotor3_2"] if c in df.columns]
    if motor_cols:
        max_motor = df[motor_cols].max(axis=1).fillna(25)
        df["health_thermal"] = np.clip(100 - (max_motor - 70).clip(lower=0) * 2, 0, 100)
    else:
        df["health_thermal"] = 100.0

    tr_cols = [c for c in ["xatmp1oeltr_2","xatmp2oeltr_2"] if c in df.columns]
    if tr_cols:
        max_tr = df[tr_cols].max(axis=1).fillna(25)
        df["health_transformer"] = np.clip(100 - (max_tr - 60).clip(lower=0) * 2.5, 0, 100)
    else:
        df["health_transformer"] = 100.0

    if "xu_battery" in df.columns:
        batt = df["xu_battery"].fillna(110)
        df["health_electrical"] = np.clip(
            100 - ((batt < 100)*50 + (batt > 125)*30 + ((batt < 105) & (batt >= 100))*20),
            0, 100
        )
    else:
        df["health_electrical"] = 100.0

    brk_pen = pd.Series(0.0, index=df.index)
    for col, wt in [("mprswemgbk", 40), ("mparkbkapp", 20), ("bresvigpebk", 30)]:
        if col in df.columns:
            brk_pen += df[col].fillna(0) * wt
    df["health_braking"] = np.clip(100 - brk_pen, 0, 100)

    df["health_score"] = (
        df["health_thermal"]     * 0.30 +
        df["health_electrical"]  * 0.25 +
        df["health_braking"]     * 0.25 +
        df["health_transformer"] * 0.20
    ).round(2)
    return df


def _add_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    dt = df[SIGNAL_TIME_COL]
    df["hour_of_day"]    = dt.dt.hour
    df["minute_of_hour"] = dt.dt.minute
    df["day_of_week"]    = dt.dt.dayofweek
    df["is_night_shift"] = ((dt.dt.hour >= 22) | (dt.dt.hour < 6)).astype(int)
    df["hour_sin"]       = np.sin(2 * np.pi * df["hour_of_day"] / 24)
    df["hour_cos"]       = np.cos(2 * np.pi * df["hour_of_day"] / 24)
    return df