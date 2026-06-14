# ============================================================
#  LocoIntel — core/health_score.py
#  Module 3: Health Score Engine
#
#  Computes per-locomotive health scores across 4 subsystems:
#    - Thermal    (motor + transformer temperatures)
#    - Electrical (battery, voltage, frequency)
#    - Braking    (pressures, emergency events)
#    - Traction   (demand signals, motor contactors)
#
#  Outputs:
#    - Instantaneous score per row
#    - Rolling score (smoothed, for trending)
#    - Per-subsystem breakdown
#    - Historical trend (last N hours)
#    - Status label: GOOD / WARNING / CRITICAL
# ============================================================

import sys as _sys, os as _os
_PROJECT_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
if _PROJECT_ROOT not in _sys.path:
    _sys.path.insert(0, _PROJECT_ROOT)

import pandas as pd
import numpy as np
import logging
from dataclasses import dataclass, field
from typing import Optional

logger = logging.getLogger(__name__)

# ── Thresholds ───────────────────────────────────────────────
# Each subsystem has NOMINAL / WARNING / CRITICAL thresholds

THERMAL_THRESHOLDS = {
    "motor_temp_warning":      70.0,   # °C
    "motor_temp_critical":    100.0,
    "transformer_warning":     60.0,
    "transformer_critical":    90.0,
}

ELECTRICAL_THRESHOLDS = {
    "battery_low_critical":    95.0,   # V
    "battery_low_warning":    102.0,
    "battery_nominal_min":    105.0,
    "battery_nominal_max":    120.0,
    "battery_high_warning":   125.0,
    "battery_high_critical":  130.0,
    "frequency_nominal":       50.0,   # Hz
    "frequency_tolerance":      2.0,
}

BRAKING_THRESHOLDS = {
    "pressure_low_warning":     3.5,   # bar
    "pressure_low_critical":    2.0,
    "emergency_brake_weight":  40.0,   # penalty points per event
    "park_brake_weight":       20.0,
    "vigilance_weight":        30.0,
}

TRACTION_THRESHOLDS = {
    "demand_overload_warning":  90.0,  # % demand
    "demand_overload_critical": 98.0,
}

# Subsystem weights for composite score
SUBSYSTEM_WEIGHTS = {
    "thermal":    0.30,
    "electrical": 0.25,
    "braking":    0.25,
    "traction":   0.20,
}

STATUS_THRESHOLDS = {
    "GOOD":     80,
    "WARNING":  55,
    "CRITICAL":  0,
}


# ── Data Classes ────────────────────────────────────────────

@dataclass
class SubsystemScore:
    name:        str
    score:       float          # 0–100
    status:      str            # GOOD / WARNING / CRITICAL
    details:     dict = field(default_factory=dict)  # sensor readings


@dataclass
class HealthSnapshot:
    locoid:             str
    timestamp:          pd.Timestamp
    composite_score:    float
    status:             str
    thermal:            SubsystemScore
    electrical:         SubsystemScore
    braking:            SubsystemScore
    traction:           SubsystemScore
    degrading:          bool            # score dropped >10 pts in last hour
    active_faults:      int


# ════════════════════════════════════════════════════════════
#  SUBSYSTEM CALCULATORS
# ════════════════════════════════════════════════════════════

def _score_thermal(row: pd.Series) -> SubsystemScore:
    """
    Score thermal health from motor + transformer temperatures.
    Uses MAX temperature across all available sensors.
    """
    motor_cols = ["xtempmotor1_2", "xtempmotor2_2", "xtempmotor3_2",
                  "xtempmotor1_1", "xtempmotor2_1", "xtempmotor3_1"]
    tr_cols    = ["xatmp1oeltr_2", "xatmp2oeltr_2", "xatmp1oelsr_2",
                  "xatmp2oelsr_2", "xatmp1oeltr_1", "xatmp2oeltr_1"]

    # Get max motor temp
    motor_vals = [float(row[c]) for c in motor_cols
                  if c in row.index and pd.notna(row[c])]
    tr_vals    = [float(row[c]) for c in tr_cols
                  if c in row.index and pd.notna(row[c])]

    max_motor = max(motor_vals) if motor_vals else 25.0
    max_tr    = max(tr_vals)    if tr_vals    else 25.0

    t = THERMAL_THRESHOLDS

    # Motor score
    if max_motor >= t["motor_temp_critical"]:
        motor_score = max(0, 20 - (max_motor - t["motor_temp_critical"]) * 2)
    elif max_motor >= t["motor_temp_warning"]:
        pct = (max_motor - t["motor_temp_warning"]) / (t["motor_temp_critical"] - t["motor_temp_warning"])
        motor_score = 100 - pct * 80
    else:
        motor_score = 100.0

    # Transformer score
    if max_tr >= t["transformer_critical"]:
        tr_score = max(0, 20 - (max_tr - t["transformer_critical"]) * 2)
    elif max_tr >= t["transformer_warning"]:
        pct = (max_tr - t["transformer_warning"]) / (t["transformer_critical"] - t["transformer_warning"])
        tr_score = 100 - pct * 80
    else:
        tr_score = 100.0

    score = round(motor_score * 0.65 + tr_score * 0.35, 2)

    return SubsystemScore(
        name="thermal",
        score=score,
        status=_to_status(score),
        details={
            "max_motor_temp_C":       round(max_motor, 1),
            "max_transformer_temp_C": round(max_tr, 1),
            "motor_score":            round(motor_score, 1),
            "transformer_score":      round(tr_score, 1),
        }
    )


def _score_electrical(row: pd.Series) -> SubsystemScore:
    """
    Score electrical health from battery voltage and frequency.
    """
    e = ELECTRICAL_THRESHOLDS

    # Battery voltage
    batt = float(row["xu_battery"]) if "xu_battery" in row.index and pd.notna(row["xu_battery"]) else 110.0

    if batt <= e["battery_low_critical"] or batt >= e["battery_high_critical"]:
        batt_score = 10.0
    elif batt <= e["battery_low_warning"] or batt >= e["battery_high_warning"]:
        batt_score = 50.0
    elif batt < e["battery_nominal_min"]:
        pct = (batt - e["battery_low_warning"]) / (e["battery_nominal_min"] - e["battery_low_warning"])
        batt_score = 50 + pct * 50
    elif batt > e["battery_nominal_max"]:
        pct = (e["battery_high_warning"] - batt) / (e["battery_high_warning"] - e["battery_nominal_max"])
        batt_score = 50 + pct * 50
    else:
        batt_score = 100.0

    # Frequency (if available)
    freq_score = 100.0
    freq_val   = None
    for fc in ["nsc1_xafun", "nsc2_xafun"]:
        if fc in row.index and pd.notna(row[fc]):
            freq_val = float(row[fc])
            dev = abs(freq_val - e["frequency_nominal"])
            freq_score = max(0, 100 - (dev / e["frequency_tolerance"]) * 50)
            break

    score = round(batt_score * 0.70 + freq_score * 0.30, 2)

    return SubsystemScore(
        name="electrical",
        score=score,
        status=_to_status(score),
        details={
            "battery_voltage_V":  round(batt, 2),
            "frequency_Hz":       round(freq_val, 2) if freq_val else None,
            "battery_score":      round(batt_score, 1),
            "frequency_score":    round(freq_score, 1),
        }
    )


def _score_braking(row: pd.Series) -> SubsystemScore:
    """
    Score braking health from pressures and emergency events.
    """
    b = BRAKING_THRESHOLDS

    # Brake pipe / cylinder pressures
    pressure_cols = ["xadrucktr_2", "xadrucksr_2", "xpressurecv_2", "xprautobkln"]
    pressures = [float(row[c]) for c in pressure_cols
                 if c in row.index and pd.notna(row[c])]

    pressure_score = 100.0
    min_pressure   = None
    if pressures:
        min_pressure = min(pressures)
        if min_pressure <= b["pressure_low_critical"]:
            pressure_score = 10.0
        elif min_pressure <= b["pressure_low_warning"]:
            pct = (min_pressure - b["pressure_low_critical"]) / (b["pressure_low_warning"] - b["pressure_low_critical"])
            pressure_score = 10 + pct * 65

    # Emergency events (binary signals — 1 = active)
    emg    = float(row["mprswemgbk"]) if "mprswemgbk" in row.index and pd.notna(row["mprswemgbk"]) else 0
    park   = float(row["mparkbkapp"]) if "mparkbkapp" in row.index and pd.notna(row["mparkbkapp"]) else 0
    vigil  = float(row["bresvigpebk"]) if "bresvigpebk" in row.index and pd.notna(row["bresvigpebk"]) else 0

    event_penalty = (emg * b["emergency_brake_weight"] +
                     park * b["park_brake_weight"] +
                     vigil * b["vigilance_weight"])

    score = round(max(0, pressure_score - event_penalty), 2)

    return SubsystemScore(
        name="braking",
        score=score,
        status=_to_status(score),
        details={
            "min_pressure_bar":     round(min_pressure, 2) if min_pressure is not None else None,
            "emergency_brake_on":   bool(emg),
            "park_brake_on":        bool(park),
            "vigilance_brake_on":   bool(vigil),
            "pressure_score":       round(pressure_score, 1),
            "event_penalty":        round(event_penalty, 1),
        }
    )


def _score_traction(row: pd.Series) -> SubsystemScore:
    """
    Score traction health from demand signals and motor contactors.
    """
    t = TRACTION_THRESHOLDS

    # Traction demand (absolute value — both motoring and braking)
    demand_cols = ["ltedemand", "lbedemand"]
    demands = [abs(float(row[c])) for c in demand_cols
               if c in row.index and pd.notna(row[c])]

    demand_score = 100.0
    max_demand   = None
    if demands:
        max_demand = max(demands)
        if max_demand >= t["demand_overload_critical"]:
            demand_score = 20.0
        elif max_demand >= t["demand_overload_warning"]:
            pct = (max_demand - t["demand_overload_warning"]) / (t["demand_overload_critical"] - t["demand_overload_warning"])
            demand_score = 100 - pct * 80

    # Motor contactors (both should be same state when in use)
    mc1 = float(row["mtrcctract1"]) if "mtrcctract1" in row.index and pd.notna(row["mtrcctract1"]) else None
    mc2 = float(row["mtrcctract2"]) if "mtrcctract2" in row.index and pd.notna(row["mtrcctract2"]) else None

    # Mismatch between contactors at speed = potential fault
    contactor_penalty = 0.0
    if mc1 is not None and mc2 is not None:
        speed = float(row["gpsspeed"]) if "gpsspeed" in row.index and pd.notna(row["gpsspeed"]) else 0
        if speed > 5 and mc1 != mc2:
            contactor_penalty = 25.0   # one motor isolated while moving

    score = round(max(0, demand_score - contactor_penalty), 2)

    return SubsystemScore(
        name="traction",
        score=score,
        status=_to_status(score),
        details={
            "max_demand_pct":       round(max_demand, 1) if max_demand is not None else None,
            "contactor1_closed":    bool(mc1) if mc1 is not None else None,
            "contactor2_closed":    bool(mc2) if mc2 is not None else None,
            "contactor_mismatch":   bool(contactor_penalty > 0),
            "demand_score":         round(demand_score, 1),
        }
    )


# ════════════════════════════════════════════════════════════
#  COMPOSITE SCORE
# ════════════════════════════════════════════════════════════

def compute_health_snapshot(row: pd.Series, active_faults: int = 0) -> HealthSnapshot:
    """
    Compute full health snapshot for a single telemetry row.
    """
    thermal    = _score_thermal(row)
    electrical = _score_electrical(row)
    braking    = _score_braking(row)
    traction   = _score_traction(row)

    w = SUBSYSTEM_WEIGHTS
    composite = round(
        thermal.score    * w["thermal"]    +
        electrical.score * w["electrical"] +
        braking.score    * w["braking"]    +
        traction.score   * w["traction"],
        2
    )

    ts = row["devicetime"] if "devicetime" in row.index else pd.Timestamp.now()
    if not isinstance(ts, pd.Timestamp):
        ts = pd.Timestamp(ts)

    return HealthSnapshot(
        locoid=str(row["locoid"]) if "locoid" in row.index else "unknown",
        timestamp=ts,
        composite_score=composite,
        status=_to_status(composite),
        thermal=thermal,
        electrical=electrical,
        braking=braking,
        traction=traction,
        degrading=False,        # set by compute_health_timeseries
        active_faults=active_faults,
    )


def _to_status(score: float) -> str:
    if score >= STATUS_THRESHOLDS["GOOD"]:
        return "GOOD"
    elif score >= STATUS_THRESHOLDS["WARNING"]:
        return "WARNING"
    return "CRITICAL"


# ════════════════════════════════════════════════════════════
#  BATCH COMPUTATION (DataFrame → Health Time Series)
# ════════════════════════════════════════════════════════════

def compute_health_timeseries(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute health scores for an entire cleaned signal DataFrame.
    Adds columns:
      - health_composite
      - health_thermal
      - health_electrical
      - health_braking
      - health_traction
      - health_status
      - health_degrading  (True if score dropped >10pts vs 1hr ago)

    Args:
        df: Cleaned signal DataFrame (output of Phase 1)

    Returns:
        df with health columns added
    """
    logger.info(f"Computing health timeseries | {len(df):,} rows")
    df = df.copy()

    scores = df.apply(
        lambda row: pd.Series({
            "health_composite":  compute_health_snapshot(row).composite_score,
            "health_thermal":    _score_thermal(row).score,
            "health_electrical": _score_electrical(row).score,
            "health_braking":    _score_braking(row).score,
            "health_traction":   _score_traction(row).score,
        }),
        axis=1
    )
    df = pd.concat([df, scores], axis=1)
    df["health_status"] = df["health_composite"].apply(_to_status)

    # Smoothed score (5-min rolling mean per loco — reduces sensor noise)
    df["health_smooth"] = (
        df.groupby("locoid")["health_composite"]
        .transform(lambda x: x.rolling(150, min_periods=1).mean())
        .round(2)
    )

    # Degrading flag: score dropped >10 points in last 30 minutes
    def flag_degrading(group):
        score_1hr_ago = group["health_smooth"].shift(900)   # ~30 min at 2s intervals
        group["health_degrading"] = (group["health_smooth"] - score_1hr_ago) < -10
        return group

    locoid_backup = df["locoid"].copy()
    df = df.groupby("locoid", group_keys=False).apply(flag_degrading).reset_index(drop=True)
    if "locoid" not in df.columns or df["locoid"].dtype.kind not in ("O", "U"):
        df["locoid"] = locoid_backup.values

    logger.info("Health timeseries done.")
    return df


# ════════════════════════════════════════════════════════════
#  LATEST SNAPSHOT PER LOCO (for API / map)
# ════════════════════════════════════════════════════════════

def get_fleet_health(df: pd.DataFrame) -> list[dict]:
    """
    Get the most recent health snapshot for every locomotive.
    Returns a list of dicts ready to serialize as JSON.
    Used by the Fleet Map API endpoint.
    """
    required_cols = ["health_composite", "health_thermal", "health_electrical",
                     "health_braking", "health_traction", "health_status"]

    if "health_composite" not in df.columns:
        logger.info("Health scores not found — computing now...")
        df = compute_health_timeseries(df)

    latest = (
        df.sort_values("devicetime")
        .groupby("locoid", as_index=False)
        .last()
    )
    # Ensure locoid is always present as a column
    if "locoid" not in latest.columns:
        latest = latest.reset_index()

    results = []
    for _, row in latest.iterrows():
        results.append({
            "locoid":       str(row["locoid"]),
            "timestamp":    str(row["devicetime"]),
            "latitude":     float(row["latitude"])  if pd.notna(row.get("latitude"))  else None,
            "longitude":    float(row["longitude"]) if pd.notna(row.get("longitude")) else None,
            "speed_kmh":    float(row["gpsspeed"])  if pd.notna(row.get("gpsspeed"))  else 0,
            "health": {
                "composite":  float(row["health_composite"]),
                "thermal":    float(row["health_thermal"]),
                "electrical": float(row["health_electrical"]),
                "braking":    float(row["health_braking"]),
                "traction":   float(row["health_traction"]),
                "status":     str(row["health_status"]),
                "degrading":  bool(row.get("health_degrading", False)),
            },
            "faultnum":     int(row["faultnum"]) if pd.notna(row.get("faultnum")) else 0,
        })

    return results


def get_health_trend(df: pd.DataFrame, locoid: str, hours: int = 24) -> list[dict]:
    """
    Get health score trend for a single loco over the last N hours.
    Returns downsampled to 1 point per 5 minutes (for charting).
    """
    if "health_composite" not in df.columns:
        df = compute_health_timeseries(df)

    loco_df = df[df["locoid"].astype(str) == str(locoid)].copy()
    loco_df = loco_df.sort_values("devicetime")

    if hours:
        cutoff = loco_df["devicetime"].max() - pd.Timedelta(hours=hours)
        loco_df = loco_df[loco_df["devicetime"] >= cutoff]

    # Downsample to 5-min intervals
    loco_df = loco_df.set_index("devicetime")
    resampled = loco_df[["health_composite", "health_thermal",
                          "health_electrical", "health_braking",
                          "health_traction", "health_status"]].resample("5min").mean()
    resampled["health_status"] = resampled["health_composite"].apply(
        lambda x: _to_status(x) if pd.notna(x) else "GOOD"
    )

    return [
        {
            "timestamp":  str(ts),
            "composite":  round(float(row["health_composite"]), 1) if pd.notna(row["health_composite"]) else None,
            "thermal":    round(float(row["health_thermal"]), 1)    if pd.notna(row["health_thermal"])    else None,
            "electrical": round(float(row["health_electrical"]), 1) if pd.notna(row["health_electrical"]) else None,
            "braking":    round(float(row["health_braking"]), 1)    if pd.notna(row["health_braking"])    else None,
            "traction":   round(float(row["health_traction"]), 1)   if pd.notna(row["health_traction"])   else None,
            "status":     str(row["health_status"]),
        }
        for ts, row in resampled.iterrows()
        if pd.notna(row["health_composite"])
    ]