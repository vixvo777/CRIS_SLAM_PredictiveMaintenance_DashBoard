# ============================================================
#  LocoIntel — etl/feature_engineering.py
#  Build ML-ready features from cleaned signal data:
#    1. Rolling statistics (mean, std, min, max)
#    2. Rate-of-change (delta) features
#    3. Subsystem health indicators
#    4. Temporal features
#    5. Fault frequency features
# ============================================================

import pandas as pd
import numpy as np
import logging
from config.settings import SIGNAL_TIME_COL

logger = logging.getLogger(__name__)

# ── Feature Groups (which sensors to roll) ──────────────────
ROLLING_FEATURES = {
    "thermal": [
        "xtempmotor1_2", "xtempmotor2_2", "xtempmotor3_2",
        "xatmp1oeltr_2", "xatmp2oeltr_2",
        "xatmp1oelsr_2", "xatmp2oelsr_2",
    ],
    "electrical": [
        "xu_battery", "xuprim_1", "xiprim_1",
        "xuun_bur1", "xuun_bur2", "xuun_bur3",
        "xuuz1_bur1", "xuuz1_bur2", "xuuz1_bur3",
        "nsc1_xafun", "nsc2_xafun",
    ],
    "braking": [
        "xadrucktr_2", "xadrucksr_2", "xprautobkln",
        "mprswemgbk", "mparkbkapp", "bresvigpebk",
    ],
    "traction": [
        "ltedemand", "lbedemand", "lt_bdem_2_3", "lt_bdem_1_3",
        "xte_be_loco", "mtrcctract1", "mtrcctract2",
    ],
    "energy": [
        "xenergkwh_plus", "xenergkwh_minus",
        "xenergymwh_ec", "xenergymwh_er",
    ],
    "speed": [
        "gpsspeed", "xspeedloco",
    ],
}

# Rolling window sizes in number of rows
# At ~2s per row: 30→1min, 150→5min, 900→30min, 1800→60min
ROLLING_WINDOWS = {
    "1min":  30,
    "5min":  150,
    "30min": 900,
}

# Columns to compute rate-of-change (delta) for
DELTA_FEATURES = [
    "xu_battery", "xuprim_1", "xiprim_1",
    "xtempmotor1_2", "xtempmotor2_2", "xtempmotor3_2",
    "xatmp1oeltr_2", "xatmp2oeltr_2",
    "xadrucktr_2", "xadrucksr_2",
    "xenergkwh_plus", "faultnum",
    "xpn_1", "xpn_2",
]


# ════════════════════════════════════════════════════════════
#  MAIN ENTRY POINT
# ════════════════════════════════════════════════════════════

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Full feature engineering pipeline.

    Args:
        df: Cleaned + labeled signal DataFrame

    Returns:
        Feature-rich DataFrame ready for ML training
    """
    logger.info(f"Starting feature engineering | shape: {df.shape}")
    df = df.copy()
    df = df.sort_values(["locoid", SIGNAL_TIME_COL]).reset_index(drop=True)

    logger.info("  Computing rolling statistics...")
    df = _add_rolling_features(df)

    logger.info("  Computing delta (rate-of-change) features...")
    df = _add_delta_features(df)

    logger.info("  Computing subsystem health scores...")
    df = _add_health_scores(df)

    logger.info("  Computing temporal features...")
    df = _add_temporal_features(df)

    logger.info("  Computing fault frequency features...")
    df = _add_fault_frequency_features(df)

    logger.info("  Computing speed profile features...")
    df = _add_speed_features(df)

    feature_cols = [c for c in df.columns if c not in _get_raw_cols(df)]
    logger.info(f"Feature engineering done | {len(feature_cols)} new features | shape: {df.shape}")
    return df


# ════════════════════════════════════════════════════════════
#  ROLLING STATISTICS
# ════════════════════════════════════════════════════════════

def _add_rolling_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    For each sensor group × rolling window:
      - mean, std, min, max
      - Per-loco group to avoid cross-loco leakage
    """
    def rolling_for_group(group: pd.DataFrame) -> pd.DataFrame:
        for window_name, n_rows in ROLLING_WINDOWS.items():
            for group_name, cols in ROLLING_FEATURES.items():
                valid_cols = [c for c in cols if c in group.columns]
                if not valid_cols:
                    continue
                subset = group[valid_cols]

                roll = subset.rolling(window=n_rows, min_periods=max(1, n_rows // 3))

                for stat, func in [("mean", roll.mean), ("std", roll.std),
                                   ("min", roll.min), ("max", roll.max)]:
                    result = func()
                    result.columns = [f"{c}_roll{window_name}_{stat}" for c in valid_cols]
                    group = pd.concat([group, result], axis=1)

                # Range = max - min (spread indicator)
                roll_min = subset.rolling(window=n_rows, min_periods=1).min()
                roll_max = subset.rolling(window=n_rows, min_periods=1).max()
                roll_range = roll_max - roll_min
                roll_range.columns = [f"{c}_roll{window_name}_range" for c in valid_cols]
                group = pd.concat([group, roll_range], axis=1)

        return group

    df = df.groupby("locoid", group_keys=False).apply(rolling_for_group)
    return df


# ════════════════════════════════════════════════════════════
#  RATE OF CHANGE (DELTA) FEATURES
# ════════════════════════════════════════════════════════════

def _add_delta_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute first-order difference and 5-row lagged difference.
    Divide by time delta (seconds) to get rate-per-second.
    """
    def delta_for_group(group: pd.DataFrame) -> pd.DataFrame:
        time_diff_s = group[SIGNAL_TIME_COL].diff().dt.total_seconds().fillna(1).clip(lower=0.1)

        for col in DELTA_FEATURES:
            if col not in group.columns:
                continue
            # Immediate delta (row-to-row)
            delta1 = group[col].diff()
            group[f"{col}_delta1"] = delta1 / time_diff_s

            # 5-row lagged delta (trend over ~10 seconds)
            delta5 = group[col].diff(5)
            time5  = time_diff_s.rolling(5).sum().fillna(1)
            group[f"{col}_delta5"] = delta5 / time5

            # Acceleration (delta of delta) — detects sudden changes
            group[f"{col}_accel"] = group[f"{col}_delta1"].diff()

        return group

    df = df.groupby("locoid", group_keys=False).apply(delta_for_group)
    return df


# ════════════════════════════════════════════════════════════
#  SUBSYSTEM HEALTH SCORES (0–100)
# ════════════════════════════════════════════════════════════

def _add_health_scores(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute instantaneous subsystem health scores.
    These are rule-based scores useful as features AND for the Health Score dashboard.

    Score logic: 100 = nominal, 0 = critical threshold breached
    """

    # ── Thermal Health ───────────────────────────────────────
    # Motor temps: nominal ≤ 70°C, warning 70–100°C, critical > 100°C
    motor_temp_cols = ["xtempmotor1_2", "xtempmotor2_2", "xtempmotor3_2"]
    available_motor = [c for c in motor_temp_cols if c in df.columns]
    if available_motor:
        max_motor_temp = df[available_motor].max(axis=1).fillna(25)
        df["health_thermal"] = np.clip(100 - (max_motor_temp - 70).clip(lower=0) * 2, 0, 100)
    else:
        df["health_thermal"] = 100.0

    # Transformer temps: nominal ≤ 60°C
    tr_temp_cols = ["xatmp1oeltr_2", "xatmp2oeltr_2"]
    available_tr = [c for c in tr_temp_cols if c in df.columns]
    if available_tr:
        max_tr_temp = df[available_tr].max(axis=1).fillna(25)
        df["health_transformer"] = np.clip(100 - (max_tr_temp - 60).clip(lower=0) * 2.5, 0, 100)
    else:
        df["health_transformer"] = 100.0

    # ── Electrical Health ────────────────────────────────────
    # Battery: nominal 105–120V
    if "xu_battery" in df.columns:
        batt = df["xu_battery"].fillna(110)
        batt_score = 100 - (
            (batt < 100).astype(float) * 50 +    # low battery → -50
            (batt > 125).astype(float) * 30 +    # over voltage → -30
            ((batt < 105) & (batt >= 100)).astype(float) * 20   # marginal
        )
        df["health_electrical"] = np.clip(batt_score, 0, 100)
    else:
        df["health_electrical"] = 100.0

    # ── Braking Health ───────────────────────────────────────
    # Emergency brake activations and pressure anomalies
    brake_penalty = pd.Series(0.0, index=df.index)

    if "mprswemgbk" in df.columns:
        brake_penalty += df["mprswemgbk"].fillna(0) * 40   # emergency = -40

    if "mparkbkapp" in df.columns:
        brake_penalty += df["mparkbkapp"].fillna(0) * 20

    if "bresvigpebk" in df.columns:
        brake_penalty += df["bresvigpebk"].fillna(0) * 30

    df["health_braking"] = np.clip(100 - brake_penalty, 0, 100)

    # ── Composite Health Score ───────────────────────────────
    df["health_score"] = (
        df["health_thermal"]     * 0.30 +
        df["health_electrical"]  * 0.25 +
        df["health_braking"]     * 0.25 +
        df["health_transformer"] * 0.20
    ).round(2)

    return df


# ════════════════════════════════════════════════════════════
#  TEMPORAL FEATURES
# ════════════════════════════════════════════════════════════

def _add_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Extract time-based features from devicetime.
    Helps the model learn time-of-day / shift patterns.
    """
    dt = df[SIGNAL_TIME_COL]
    df["hour_of_day"]    = dt.dt.hour
    df["minute_of_hour"] = dt.dt.minute
    df["day_of_week"]    = dt.dt.dayofweek       # 0=Mon, 6=Sun
    df["is_night_shift"] = ((dt.dt.hour >= 22) | (dt.dt.hour < 6)).astype(int)
    df["is_peak_hours"]  = ((dt.dt.hour >= 7) & (dt.dt.hour <= 21)).astype(int)

    # Sine/cosine encoding of hour (captures cyclical nature)
    df["hour_sin"] = np.sin(2 * np.pi * df["hour_of_day"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour_of_day"] / 24)

    return df


# ════════════════════════════════════════════════════════════
#  FAULT FREQUENCY FEATURES
# ════════════════════════════════════════════════════════════

def _add_fault_frequency_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Rolling count of faultnum changes — detects increasing fault rate.
    A rising faultnum indicates multiple fault events are accumulating.
    """
    def fault_freq_for_group(group: pd.DataFrame) -> pd.DataFrame:
        if "faultnum" not in group.columns:
            return group

        # Count how many times faultnum increased in last N rows
        fault_increased = (group["faultnum"].diff() > 0).astype(int)

        for window_name, n_rows in ROLLING_WINDOWS.items():
            group[f"fault_rate_{window_name}"] = (
                fault_increased.rolling(n_rows, min_periods=1).sum()
            )

        # Current faultnum deviation from its 30-min rolling mean
        roll_mean = group["faultnum"].rolling(900, min_periods=1).mean()
        group["faultnum_deviation"] = group["faultnum"] - roll_mean

        return group

    df = df.groupby("locoid", group_keys=False).apply(fault_freq_for_group)
    return df


# ════════════════════════════════════════════════════════════
#  SPEED PROFILE FEATURES
# ════════════════════════════════════════════════════════════

def _add_speed_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Speed-based features: acceleration, coasting detection, stop detection.
    """
    def speed_for_group(group: pd.DataFrame) -> pd.DataFrame:
        if "gpsspeed" not in group.columns:
            return group

        speed = group["gpsspeed"].fillna(0).astype(float)
        time_diff_s = group[SIGNAL_TIME_COL].diff().dt.total_seconds().fillna(1).clip(lower=0.1)

        # Acceleration (km/h per second)
        group["speed_accel"] = speed.diff() / time_diff_s

        # Is the loco stationary?
        group["is_stopped"] = (speed < 2).astype(int)

        # Is the loco coasting (low traction demand but moving)?
        if "ltedemand" in group.columns:
            group["is_coasting"] = (
                (speed > 10) & (group["ltedemand"].abs() < 5)
            ).astype(int)

        # Speed deviation from 5-min rolling mean (sudden changes)
        speed_roll = speed.rolling(150, min_periods=1).mean()
        group["speed_deviation"] = speed - speed_roll

        # Harsh braking: negative acceleration beyond -0.5 km/h/s
        group["harsh_brake_event"] = (group["speed_accel"] < -0.5).astype(int)

        return group

    df = df.groupby("locoid", group_keys=False).apply(speed_for_group)
    return df


def _get_raw_cols(df: pd.DataFrame) -> list:
    """Return list of original (non-engineered) columns."""
    engineered_patterns = [
        "_roll", "_delta", "_accel", "health_", "hour_", "is_",
        "fault_rate", "faultnum_dev", "speed_", "harsh_"
    ]
    return [c for c in df.columns if not any(p in c for p in engineered_patterns)]
