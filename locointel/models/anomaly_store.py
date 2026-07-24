"""
LocoIntel — models/anomaly_store.py
Serves pre-computed anomaly scores with operational context filtering.

v2 changes
----------
- Reads from SIGNAL_PARQUET_DIR (Hive-partitioned by locoid/month)
  instead of CLEAN_SIGNAL_PATH (single flat file).
- Sensor groups aligned with anomaly_detector.py v2:
  braking group removed, pantograph group added.
- SUPPRESSED_SENSORS expanded to include nsc1/2_xafun (AC frequency noise).
- Scoring runs per-locoid partition so RAM stays bounded regardless of
  total dataset size.
"""

import sys as _sys, os as _os
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
if _ROOT not in _sys.path:
    _sys.path.insert(0, _ROOT)

import pandas as pd
import numpy as np
import logging
from pathlib import Path
from typing import Optional

from models.anomaly_detector import (
    load_model, score_dataframe,
    ANOMALY_SENSOR_GROUPS, ALL_ANOMALY_SENSORS, SENSOR_LABELS, WINDOW_SIZE,
)
from models.operational_config import (
    STATIONARY_KMH, SUPPRESSED_SENSORS, STATIONARY_SUPPRESSED,
    THERMAL_PRESSURE_SENSORS, SENSOR_THRESHOLDS, GLITCH_BURST_ROWS,
    SUSTAINED_BURST_ROWS, GLITCH_ERROR_OVERRIDE, HIGH_RECON_ERROR,
    MEDIUM_RECON_ERROR, add_operational_context,
)

try:
    from config.settings import SIGNAL_PARQUET_DIR, OUTPUT_DIR
except ImportError:
    OUTPUT_DIR        = _os.path.join(_ROOT, "output")
    SIGNAL_PARQUET_DIR = _os.path.join(OUTPUT_DIR, "signal_partitions")

SCORES_PATH = _os.path.join(OUTPUT_DIR, "anomaly_scores.parquet")
logger      = logging.getLogger(__name__)

# Binary sensors excluded from "top anomalous sensor" selection
BINARY_SENSORS = frozenset({
    "mprswemgbk", "mparkbkapp", "bresvigpebk",
    "mtrcctract1", "mtrcctract2", "mvcb_on",
    "ltrvdirfor",  "ltrvdirrev", "lconstspeed",
})

# All sensors suppressed from anomaly surfacing (noise / not actionable)
_ALL_SUPPRESSED = SUPPRESSED_SENSORS | frozenset({"nsc1_xafun", "nsc2_xafun"})


def _safe(v, d=0.0):
    try:
        f = float(v)
        return d if (f != f or abs(f) == float("inf")) else f
    except Exception:
        return d


def _subsystem(sensor):
    for sub, sensors in ANOMALY_SENSOR_GROUPS.items():
        if sensor in sensors:
            return sub
    return "other"


def _physics_sev(sensor, actual, moving):
    t = SENSOR_THRESHOLDS.get(sensor)
    if not t:
        return None
    if sensor in STATIONARY_SUPPRESSED and not moving:
        return None
    inv = t["inv"]
    if inv:
        if actual <= t["crit"]: return "HIGH"
        if actual <= t["warn"]: return "MEDIUM"
        return "LOW"
    else:
        if actual >= t["crit"]: return "HIGH"
        if actual >= t["warn"]: return "MEDIUM"
        return "LOW"


def _cap_severity(sev, max_sev):
    order = {"LOW": 0, "MEDIUM": 1, "HIGH": 2}
    return sev if order.get(sev, 0) <= order.get(max_sev, 2) else max_sev


# ════════════════════════════════════════════════════════════
#  PARQUET LOADER — reads scored partitions or runs inference
# ════════════════════════════════════════════════════════════

def _load_or_score_from_parquet(artifacts) -> pd.DataFrame:
    """
    Load anomaly_scores.parquet if it exists and is fresh.
    Otherwise read SIGNAL_PARQUET_DIR partition-by-partition, score each
    locoid, and write the combined scores to anomaly_scores.parquet.

    This keeps RAM bounded: one locoid's data at a time.
    """
    scores_path = Path(SCORES_PATH)
    parquet_dir = Path(SIGNAL_PARQUET_DIR)

    # ── Fast path: scores already computed ───────────────────
    if scores_path.exists():
        logger.info(f"Loading cached anomaly scores from {SCORES_PATH}")
        df = pd.read_parquet(SCORES_PATH)
        df = df.dropna(subset=["locoid"])
        df["locoid"]     = df["locoid"].astype(str).str.strip()
        df["devicetime"] = pd.to_datetime(df["devicetime"], errors="coerce")
        return df

    # ── Score from partitioned Parquet ────────────────────────
    if not parquet_dir.exists():
        logger.warning(f"SIGNAL_PARQUET_DIR not found: {parquet_dir}")
        return pd.DataFrame()

    if artifacts is None:
        logger.warning("No anomaly model — cannot score.")
        return pd.DataFrame()

    logger.info(f"Scoring from Parquet partitions in {parquet_dir} …")

    # Discover unique locoids from partition folder names
    loco_dirs = sorted([
        p for p in parquet_dir.iterdir()
        if p.is_dir() and p.name.startswith("locoid=")
    ])
    if not loco_dirs:
        # Try flat parquet (non-partitioned fallback)
        try:
            full_df = pd.read_parquet(parquet_dir)
            scored  = score_dataframe(full_df, artifacts)
            scored.to_parquet(SCORES_PATH, index=False)
            return scored
        except Exception as e:
            logger.error(f"Cannot read parquet: {e}")
            return pd.DataFrame()

    scored_frames = []
    for loco_dir in loco_dirs:
        locoid = loco_dir.name.replace("locoid=", "")
        try:
            loco_df = pd.read_parquet(loco_dir)
            loco_df["devicetime"] = pd.to_datetime(loco_df["devicetime"], errors="coerce")

            # Only score moving rows (stationary = constant anomaly noise)
            loco_ctx = add_operational_context(loco_df)
            moving   = loco_ctx[loco_ctx["_moving"]].copy()
            if moving.empty:
                logger.info(f"  Loco {locoid}: all stationary — skip scoring")
                continue

            scored = score_dataframe(moving, artifacts)
            scored_frames.append(scored)
            logger.info(f"  Loco {locoid}: {len(scored):,} rows scored")
        except Exception as e:
            logger.warning(f"  Loco {locoid} scoring failed: {e}")

    if not scored_frames:
        return pd.DataFrame()

    combined = pd.concat(scored_frames, ignore_index=True)
    combined.to_parquet(SCORES_PATH, index=False)
    logger.info(f"Scores saved → {SCORES_PATH} ({len(combined):,} rows)")
    return combined


# ════════════════════════════════════════════════════════════
#  ANOMALY STORE
# ════════════════════════════════════════════════════════════

class AnomalyStore:
    def __init__(self):
        self._df: Optional[pd.DataFrame] = None
        self._loaded = False

    def load(self, signal_df=None):
        """
        Load anomaly scores. Priority:
          1. Cached anomaly_scores.parquet
          2. Score from SIGNAL_PARQUET_DIR partitions (if model available)
          3. Score from signal_df argument (legacy / single-loco use)
        """
        artifacts = load_model()

        df = _load_or_score_from_parquet(artifacts)

        if df.empty and signal_df is not None:
            # Fallback: score supplied df directly (used by API when no parquet)
            if artifacts:
                logger.info("Scoring supplied signal_df …")
                df = score_dataframe(signal_df, artifacts)
                df.to_parquet(SCORES_PATH, index=False)
            else:
                logger.warning("No model and no scores — anomaly store empty.")
                self._df     = pd.DataFrame()
                self._loaded = False
                return

        if df.empty:
            logger.warning("Anomaly store: no data loaded.")
            self._df     = pd.DataFrame()
            self._loaded = False
            return

        # ── Post-load normalisation ───────────────────────────
        df = df.dropna(subset=["locoid"])
        df["locoid"]     = df["locoid"].astype(str).str.strip()
        df["devicetime"] = pd.to_datetime(df["devicetime"], errors="coerce")

        # Rank-normalize anomaly_score to 0–1 percentile
        if "anomaly_score" in df.columns:
            df["anomaly_score"] = df["anomaly_score"].rank(pct=True)

        # Normalize subsystem scores to 0–1
        for col in [f"anomaly_{s}" for s in ANOMALY_SENSOR_GROUPS]:
            if col in df.columns:
                raw      = df[col]
                p05, p95 = raw.quantile(0.05), raw.quantile(0.95)
                df[col]  = ((raw - p05) / (p95 - p05)).clip(0, 1) if p95 > p05 else 0.5

        df["anomaly_flag"] = df["anomaly_score"] > 0.75

        # Add operational context if not already present
        if "_moving" not in df.columns:
            logger.info("Computing operational context (halt detection) …")
            df = add_operational_context(df)

        self._df     = df
        self._loaded = True
        logger.info(
            f"AnomalyStore loaded | {len(df):,} rows | "
            f"moving: {df['_moving'].mean():.1%} | "
            f"in recovery: {df['_in_recovery'].mean():.1%}"
        )

    # ── Fleet summary ─────────────────────────────────────────
    def get_fleet_anomaly_summary(self):
        if self._df is None or self._df.empty:
            return []
        results = []
        for locoid, grp in self._df.groupby("locoid"):
            max_score = _safe(grp["anomaly_score"].max())

            # Count anomalies only while moving AND not suppressed
            op_grp    = grp[grp["_moving"] & ~grp["_suppress_all"]]
            count_24h = int((op_grp["anomaly_score"] > 0.75).sum())

            # Best sensor = highest reconstruction error while moving,
            # excluding binary and suppressed sensors
            sensor_cols = [
                c for c in grp.columns
                if c.endswith("_recon_error")
                and c.replace("_recon_error", "") not in _ALL_SUPPRESSED
                and c.replace("_recon_error", "") not in BINARY_SENSORS
            ]
            top_sensor = "unknown"
            top_subsys = "unknown"
            if sensor_cols and not op_grp.empty:
                means      = op_grp[sensor_cols].mean()
                top_col    = means.idxmax()
                top_sensor = top_col.replace("_recon_error", "")
                top_subsys = _subsystem(top_sensor)

            results.append({
                "locoid":            str(locoid),
                "max_anomaly_score": int(round(max_score * 100)),
                "anomaly_count_24h": count_24h,
                "top_sensor":        str(top_sensor),
                "top_subsystem":     str(top_subsys),
            })
        return sorted(results, key=lambda x: -x["max_anomaly_score"])

    # ── Top events ────────────────────────────────────────────
    def get_top_anomaly_events(self, limit=50):
        if self._df is None or self._df.empty:
            return []

        anomalous = self._df[
            self._df["anomaly_flag"] & ~self._df["_suppress_all"]
        ].copy()
        if anomalous.empty:
            return []

        # Burst detection
        anomalous = anomalous.sort_values(["locoid", "devicetime"])
        anomalous["_grp"] = (
            (anomalous["anomaly_flag"] != anomalous["anomaly_flag"].shift()) |
            (anomalous["locoid"]       != anomalous["locoid"].shift())
        ).cumsum()
        anomalous["_burst"] = anomalous.groupby("_grp")["_grp"].transform("count")
        anomalous = anomalous.sort_values("anomaly_score", ascending=False)

        events = []
        for _, row in anomalous.iterrows():
            if len(events) >= limit:
                break

            moving     = bool(row.get("_moving", True))
            in_rec     = bool(row.get("_in_recovery", False))
            burst      = int(row.get("_burst", 1))
            max_sev    = str(row.get("_max_severity", "HIGH"))
            supp_therm = bool(row.get("_suppress_thermal", False))
            halt_dur   = _safe(row.get("_halt_duration_min", 0))

            # Select candidate sensors — exclude suppressed, binary, stationary-only
            err_cols = [
                c for c in row.index
                if c.endswith("_recon_error")
                and c.replace("_recon_error", "") not in BINARY_SENSORS
                and c.replace("_recon_error", "") not in _ALL_SUPPRESSED
                and c.replace("_recon_error", "") not in STATIONARY_SUPPRESSED
            ]
            if supp_therm:
                err_cols = [
                    c for c in err_cols
                    if c.replace("_recon_error", "") not in THERMAL_PRESSURE_SENSORS
                ]
            if not err_cols:
                continue

            errs = {
                c.replace("_recon_error", ""): _safe(row[c])
                for c in err_cols
                if pd.notna(row[c]) and _safe(row[c]) > 0
            }
            if not errs:
                continue

            top_sensor = max(errs, key=errs.get)
            err_val    = errs[top_sensor]
            actual     = _safe(row.get(top_sensor, 0))
            expected   = actual - err_val

            # Glitch filter
            if burst <= GLITCH_BURST_ROWS and err_val < GLITCH_ERROR_OVERRIDE:
                continue

            # Trivial difference filter (< 2% relative)
            rng = max(abs(actual), abs(expected), 1.0)
            if abs(actual - expected) / rng < 0.02:
                continue

            # Severity
            phys_sev = _physics_sev(top_sensor, actual, moving)
            if err_val >= HIGH_RECON_ERROR and burst >= SUSTAINED_BURST_ROWS:
                err_sev = "HIGH"
            elif err_val >= HIGH_RECON_ERROR or burst >= SUSTAINED_BURST_ROWS:
                err_sev = "MEDIUM"
            elif err_val >= MEDIUM_RECON_ERROR:
                err_sev = "MEDIUM"
            else:
                err_sev = "LOW"

            severity = _cap_severity(phys_sev or err_sev, max_sev)

            # Context note
            t = SENSOR_THRESHOLDS.get(top_sensor, {})
            ctx_parts = []
            if t:
                ctx_parts.append(
                    f"{t.get('desc','sensor')} | "
                    f"warn={t.get('warn','?')}{t.get('unit','')} "
                    f"crit={t.get('crit','?')}{t.get('unit','')}"
                )
            if in_rec:
                ctx_parts.append(
                    f"Post-halt recovery "
                    f"({'long halt' if halt_dur >= 60 else 'short halt'} "
                    f"{halt_dur:.0f} min)"
                )
            if burst <= GLITCH_BURST_ROWS:
                ctx_parts.append(f"Short burst ({burst*2}s)")
            elif burst >= SUSTAINED_BURST_ROWS:
                ctx_parts.append(f"Sustained ({burst*2}s) — investigate")

            events.append({
                "locoid":             str(row["locoid"]),
                "timestamp":          str(row["devicetime"]),
                "sensor":             str(top_sensor),
                "sensor_label":       str(SENSOR_LABELS.get(top_sensor, top_sensor)),
                "anomaly_score":      int(round(_safe(row["anomaly_score"]) * 100)),
                "actual_value":       round(actual, 3),
                "expected_value":     round(expected, 3),
                "subsystem":          str(_subsystem(top_sensor)),
                "severity":           str(severity),
                "moving":             moving,
                "in_recovery":        in_rec,
                "burst_duration_sec": burst * 2,
                "sustained":          burst >= SUSTAINED_BURST_ROWS,
                "context":            " | ".join(ctx_parts),
            })

        return events

    # ── Timeline ──────────────────────────────────────────────
    def get_loco_anomaly_timeline(self, locoid, hours=24):
        if self._df is None or self._df.empty:
            return []
        df = self._df[self._df["locoid"] == str(locoid).strip()].copy()
        if df.empty:
            return []
        df     = df.sort_values("devicetime")
        cutoff = df["devicetime"].max() - pd.Timedelta(hours=hours)
        df     = df[df["devicetime"] >= cutoff].set_index("devicetime")

        cols = ["anomaly_score"] + [
            f"anomaly_{s}" for s in ANOMALY_SENSOR_GROUPS
            if f"anomaly_{s}" in df.columns
        ]
        resampled = df[[c for c in cols if c in df.columns]].resample("5min").mean()

        return [
            {
                "timestamp":        str(ts),
                "anomaly_score":    round(_safe(row.get("anomaly_score", 0)), 4),
                "subsystem_scores": {
                    s: round(_safe(row.get(f"anomaly_{s}", 0)), 4)
                    for s in ANOMALY_SENSOR_GROUPS
                },
            }
            for ts, row in resampled.iterrows()
            if pd.notna(row.get("anomaly_score"))
        ]

    # ── Sensor chart ──────────────────────────────────────────
    def get_sensor_anomaly(self, locoid, sensor, limit=500):
        if self._df is None or self._df.empty:
            return []
        err_col  = f"{sensor}_recon_error"
        flag_col = f"{sensor}_is_anomaly"
        if sensor not in self._df.columns or err_col not in self._df.columns:
            return []
        df = self._df[self._df["locoid"] == str(locoid).strip()].copy()
        df = df.sort_values("devicetime").tail(limit)
        return [
            {
                "timestamp":     str(row["devicetime"]),
                "actual":        round(_safe(row.get(sensor, 0)), 4),
                "reconstructed": round(
                    _safe(row.get(sensor, 0)) - _safe(row.get(err_col, 0)), 4
                ),
                "error":         round(_safe(row.get(err_col, 0)), 6),
                "is_anomaly":    bool(row.get(flag_col, False)),
                "moving":        bool(row.get("_moving", True)),
                "in_recovery":   bool(row.get("_in_recovery", False)),
            }
            for _, row in df.iterrows()
        ]

    @property
    def loaded(self) -> bool:
        return self._loaded


anomaly_store = AnomalyStore()