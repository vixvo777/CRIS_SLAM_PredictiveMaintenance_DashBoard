# ============================================================
#  LocoIntel — models/anomaly_store.py
#  Phase 4: Serves pre-computed anomaly scores to the API.
# ============================================================

import sys as _sys, os as _os
_PROJECT_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
if _PROJECT_ROOT not in _sys.path:
    _sys.path.insert(0, _PROJECT_ROOT)

import pandas as pd
import numpy as np
import logging
from pathlib import Path
from typing import Optional
from datetime import datetime

from models.anomaly_detector import (
    load_model, score_dataframe,
    ANOMALY_SENSOR_GROUPS, ALL_ANOMALY_SENSORS, SENSOR_LABELS,
    WINDOW_SIZE,
)
from config.settings import CLEAN_SIGNAL_PATH

SCORES_PATH = _os.path.join(_PROJECT_ROOT, "output", "anomaly_scores.parquet")

logger = logging.getLogger(__name__)

# ── Physics-based thresholds ──────────────────────────────────
SENSOR_THRESHOLDS = {
    "xtempmotor1_2":  {"warn": 70,   "crit": 100,  "inverted": False},
    "xtempmotor2_2":  {"warn": 70,   "crit": 100,  "inverted": False},
    "xtempmotor3_2":  {"warn": 70,   "crit": 100,  "inverted": False},
    "xatmp1oeltr_2":  {"warn": 60,   "crit": 90,   "inverted": False},
    "xatmp2oeltr_2":  {"warn": 60,   "crit": 90,   "inverted": False},
    "xu_battery":     {"warn": 102,  "crit": 95,   "inverted": True},
    "xadrucktr_2":    {"warn": 3.5,  "crit": 2.0,  "inverted": True},
    "xadrucksr_2":    {"warn": 3.5,  "crit": 2.0,  "inverted": True},
    "xprautobkln":    {"warn": 3.5,  "crit": 2.0,  "inverted": True},
    "gpsspeed":       {"warn": 120,  "crit": 140,  "inverted": False},
    "xuprim_1":       {"warn": 260,  "crit": 300,  "inverted": False},
    "xiprim_1":       {"warn": 35,   "crit": 45,   "inverted": False},
    "nsc1_xafun":     {"warn": 49,   "crit": 48,   "inverted": True},
    "nsc2_xafun":     {"warn": 49,   "crit": 48,   "inverted": True},
}

BINARY_SENSORS = {
    "mprswemgbk", "mparkbkapp", "bresvigpebk",
    "mtrcctract1", "mtrcctract2", "mvcb_on",
    "ltrvdirfor", "ltrvdirrev", "lconstspeed",
}

SEVERITY_THRESHOLDS = {"HIGH": 0.80, "MEDIUM": 0.50, "LOW": 0.0}


def _safe_float(v, default=0.0) -> float:
    """Convert to Python float, replacing NaN/Inf/None with default."""
    try:
        f = float(v)
        if f != f or f == float('inf') or f == float('-inf'):
            return default
        return f
    except Exception:
        return default


def _value_to_severity(sensor: str, value: float) -> Optional[str]:
    t = SENSOR_THRESHOLDS.get(sensor)
    if t is None:
        return None
    inv = t.get("inverted", False)
    if inv:
        if value <= t["crit"]:  return "HIGH"
        if value <= t["warn"]:  return "MEDIUM"
        return "LOW"
    else:
        if value >= t["crit"]:  return "HIGH"
        if value >= t["warn"]:  return "MEDIUM"
        return "LOW"


def _score_to_severity(score: float) -> str:
    if score >= SEVERITY_THRESHOLDS["HIGH"]:   return "HIGH"
    if score >= SEVERITY_THRESHOLDS["MEDIUM"]: return "MEDIUM"
    return "LOW"


def _sensor_to_subsystem(sensor: str) -> str:
    for subsys, sensors in ANOMALY_SENSOR_GROUPS.items():
        if sensor in sensors:
            return subsys
    return "other"


class AnomalyStore:

    def __init__(self):
        self._df: Optional[pd.DataFrame] = None
        self._loaded = False

    def load(self, signal_df: Optional[pd.DataFrame] = None):
        if Path(SCORES_PATH).exists():
            logger.info(f"Loading pre-computed anomaly scores from {SCORES_PATH}")
            self._df = pd.read_parquet(SCORES_PATH)

            if "anomaly_score" in self._df.columns:
                self._df["anomaly_score"] = self._df["anomaly_score"].rank(pct=True)

            for col in ["anomaly_thermal", "anomaly_electrical",
                        "anomaly_braking", "anomaly_traction"]:
                if col in self._df.columns:
                    raw = self._df[col]
                    p05, p95 = raw.quantile(0.05), raw.quantile(0.95)
                    if p95 > p05:
                        self._df[col] = ((raw - p05) / (p95 - p05)).clip(0, 1)
                    else:
                        self._df[col] = 0.5

            self._df["anomaly_flag"] = self._df["anomaly_score"] > 0.75
            self._df["devicetime"]   = pd.to_datetime(self._df["devicetime"], errors="coerce")
            self._df["locoid"]       = self._df["locoid"].astype(str).str.strip()

            logger.info(f"Loaded {len(self._df):,} scored rows")
            self._loaded = True
            return

        artifacts = load_model()
        if artifacts and signal_df is not None:
            logger.info("Running anomaly inference on signal data...")
            self._df = score_dataframe(signal_df, artifacts)
            self._df.to_parquet(SCORES_PATH, index=False)
            logger.info(f"Inference complete. Saved to {SCORES_PATH}")
            self._loaded = True
            return

        logger.warning("No anomaly scores found — generating synthetic demo data")
        self._df = self._generate_synthetic(signal_df)
        self._loaded = True

    def _generate_synthetic(self, signal_df: Optional[pd.DataFrame]) -> pd.DataFrame:
        if signal_df is not None:
            df = signal_df.copy()
        else:
            try:
                df = pd.read_parquet(CLEAN_SIGNAL_PATH)
            except Exception:
                logger.error("Cannot generate synthetic data — no signal data available")
                return pd.DataFrame()

        df["devicetime"] = pd.to_datetime(df["devicetime"], errors="coerce")
        df["locoid"]     = df["locoid"].astype(str).str.strip()

        rng      = np.random.default_rng(42)
        n        = len(df)
        loco_ids = df["locoid"].astype(str).values

        loco_risk    = {"31604": (0.15, 0.05), "99001": (0.45, 0.15),
                        "99002": (0.75, 0.15), "99003": (0.55, 0.18)}
        default_risk = (0.25, 0.10)

        base_score = np.zeros(n)
        for i, lid in enumerate(loco_ids):
            mu, sigma = loco_risk.get(lid, default_risk)
            base_score[i] = np.clip(rng.normal(mu, sigma), 0, 1)

        spike_idx = rng.choice(n, size=int(n * 0.03), replace=False)
        base_score[spike_idx] = np.clip(
            base_score[spike_idx] + rng.uniform(0.2, 0.4, len(spike_idx)), 0, 1
        )

        df["anomaly_score"] = base_score
        df["anomaly_flag"]  = base_score > 0.60

        for subsys in ANOMALY_SENSOR_GROUPS:
            sub_score = (base_score * rng.uniform(0.5, 1.5, n)).clip(0, 1)
            df[f"anomaly_{subsys}"] = sub_score

        for sensor in ALL_ANOMALY_SENSORS:
            if sensor in df.columns:
                err = (rng.exponential(0.05, n) * base_score).clip(0, 2)
                df[f"{sensor}_recon_error"] = err
                df[f"{sensor}_is_anomaly"]  = err > 0.15

        return df

    # ── Query methods ─────────────────────────────────────────────

    def get_fleet_anomaly_summary(self) -> list[dict]:
        if self._df is None or self._df.empty:
            return []

        results = []
        for locoid, group in self._df.groupby("locoid"):
            max_score = _safe_float(group["anomaly_score"].max())
            count_24h = int(group["anomaly_flag"].sum())

            sensor_cols = [c for c in group.columns if c.endswith("_recon_error")]
            top_sensor  = "unknown"
            top_subsys  = "unknown"
            if sensor_cols:
                means      = group[sensor_cols].mean()
                top_col    = means.idxmax()
                top_sensor = top_col.replace("_recon_error", "")
                top_subsys = _sensor_to_subsystem(top_sensor)

            results.append({
                "locoid":            str(locoid),
                "max_anomaly_score": round(max_score * 100),
                "anomaly_count_24h": count_24h,
                "top_sensor":        str(top_sensor),
                "top_subsystem":     str(top_subsys),
            })

        return sorted(results, key=lambda x: -x["max_anomaly_score"])

    def get_top_anomaly_events(self, limit: int = 50) -> list[dict]:
        if self._df is None or self._df.empty:
            return []

        anomalous = self._df[self._df["anomaly_flag"]].copy()
        if anomalous.empty:
            return []

        anomalous = anomalous.sort_values("anomaly_score", ascending=False)

        events = []
        for _, row in anomalous.iterrows():
            if len(events) >= limit:
                break

            sensor_err_cols = [
                c for c in row.index
                if c.endswith("_recon_error")
                and c.replace("_recon_error", "") not in BINARY_SENSORS
            ]
            if not sensor_err_cols:
                continue

            errs = {
                c.replace("_recon_error", ""): _safe_float(row[c])
                for c in sensor_err_cols
                if pd.notna(row[c]) and _safe_float(row[c]) > 0
            }
            if not errs:
                continue

            top_sensor = max(errs, key=errs.get)
            actual     = _safe_float(row.get(top_sensor, 0))
            err_val    = _safe_float(row.get(f"{top_sensor}_recon_error", 0))
            expected   = actual - err_val

            sensor_range = max(abs(actual), abs(expected), 1.0)
            if abs(actual - expected) / sensor_range < 0.02:
                continue

            score    = _safe_float(row["anomaly_score"])
            severity = _value_to_severity(top_sensor, actual) or _score_to_severity(score)

            events.append({
                "locoid":         str(row["locoid"]),
                "timestamp":      str(row["devicetime"]),
                "sensor":         str(top_sensor),
                "sensor_label":   str(SENSOR_LABELS.get(top_sensor, top_sensor)),
                "anomaly_score":  int(round(score * 100)),
                "actual_value":   round(actual, 3),
                "expected_value": round(expected, 3),
                "subsystem":      str(_sensor_to_subsystem(top_sensor)),
                "severity":       str(severity),
            })

        return events

    def get_loco_anomaly_timeline(self, locoid: str, hours: int = 24) -> list[dict]:
        if self._df is None or self._df.empty:
            return []

        df = self._df.copy()
        df["locoid"] = df["locoid"].astype(str).str.strip()
        df = df[df["locoid"] == str(locoid).strip()].copy()
        logger.info(f"Anomaly timeline: loco={locoid}, matched={len(df)} rows")

        if df.empty:
            return []

        df = df.sort_values("devicetime")
        cutoff    = df["devicetime"].max() - pd.Timedelta(hours=hours)
        df        = df[df["devicetime"] >= cutoff].set_index("devicetime")

        resample_cols = ["anomaly_score"] + [
            f"anomaly_{s}" for s in ANOMALY_SENSOR_GROUPS
            if f"anomaly_{s}" in df.columns
        ]
        valid_cols = [c for c in resample_cols if c in df.columns]
        resampled  = df[valid_cols].resample("5min").mean()

        return [
            {
                "timestamp":    str(ts),
                "anomaly_score": round(_safe_float(row.get("anomaly_score", 0)), 4),
                "subsystem_scores": {
                    s: round(_safe_float(row.get(f"anomaly_{s}", 0)), 4)
                    for s in ANOMALY_SENSOR_GROUPS
                },
            }
            for ts, row in resampled.iterrows()
            if pd.notna(row.get("anomaly_score"))
        ]

    def get_sensor_anomaly(
        self, locoid: str, sensor: str, limit: int = 500
    ) -> list[dict]:
        if self._df is None or self._df.empty:
            return []

        err_col  = f"{sensor}_recon_error"
        flag_col = f"{sensor}_is_anomaly"

        if sensor not in self._df.columns or err_col not in self._df.columns:
            return []

        df = self._df.copy()
        df["locoid"] = df["locoid"].astype(str).str.strip()
        df = df[df["locoid"] == str(locoid).strip()].copy()
        df = df.sort_values("devicetime").tail(limit)

        return [
            {
                "timestamp":     str(row["devicetime"]),
                "actual":        round(_safe_float(row.get(sensor, 0)), 4),
                "reconstructed": round(_safe_float(row.get(sensor, 0)) - _safe_float(row.get(err_col, 0)), 4),
                "error":         round(_safe_float(row.get(err_col, 0)), 6),
                "is_anomaly":    bool(row.get(flag_col, False)),
            }
            for _, row in df.iterrows()
        ]


# ── Global singleton ──────────────────────────────────────────
anomaly_store = AnomalyStore()