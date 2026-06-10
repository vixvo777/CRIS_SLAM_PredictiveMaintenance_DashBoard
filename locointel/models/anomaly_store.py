# ============================================================
#  LocoIntel — models/anomaly_store.py
#  Phase 4: Serves pre-computed anomaly scores to the API.
#
#  If anomaly_scores.parquet exists → loads it.
#  If not → runs inference on clean signal data at startup.
# ============================================================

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

SCORES_PATH = "output/anomaly_scores.parquet"

logger = logging.getLogger(__name__)

SEVERITY_THRESHOLDS = {"HIGH": 0.7, "MEDIUM": 0.4, "LOW": 0.0}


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
    """Loads and serves anomaly scores."""

    def __init__(self):
        self._df: Optional[pd.DataFrame] = None
        self._loaded = False

    def load(self, signal_df: Optional[pd.DataFrame] = None):
        """
        Load anomaly scores. Priority:
          1. Pre-computed anomaly_scores.parquet (fastest)
          2. Run inference using saved model on signal_df
          3. Generate synthetic anomaly data (fallback for demo)
        """
        if Path(SCORES_PATH).exists():
            logger.info(f"Loading pre-computed anomaly scores from {SCORES_PATH}")
            self._df = pd.read_parquet(SCORES_PATH)
            self._df["devicetime"] = pd.to_datetime(self._df["devicetime"], errors="coerce")
            self._df["locoid"]     = self._df["locoid"].astype(str).str.strip()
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

        # Fallback: generate synthetic anomaly data for demo
        logger.warning("No anomaly model or scores found — generating synthetic demo data")
        self._df = self._generate_synthetic(signal_df)
        self._loaded = True

    def _generate_synthetic(self, signal_df: Optional[pd.DataFrame]) -> pd.DataFrame:
        """Generate synthetic anomaly scores for demo purposes."""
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

        rng = np.random.default_rng(42)
        n   = len(df)

        # Synthetic anomaly score: mostly low, occasional spikes
        base_score = rng.exponential(0.1, n).clip(0, 1)
        # Inject ~3% anomaly spikes
        spike_idx  = rng.choice(n, size=int(n * 0.03), replace=False)
        base_score[spike_idx] = rng.uniform(0.5, 1.0, len(spike_idx))

        df["anomaly_score"] = base_score
        df["anomaly_flag"]  = base_score > 0.4

        for subsys in ANOMALY_SENSOR_GROUPS:
            sub_score = (base_score * rng.uniform(0.5, 1.5, n)).clip(0, 1)
            df[f"anomaly_{subsys}"] = sub_score

        for sensor in ALL_ANOMALY_SENSORS:
            if sensor in df.columns:
                err = (rng.exponential(0.05, n) * base_score).clip(0, 2)
                df[f"{sensor}_recon_error"] = err
                df[f"{sensor}_is_anomaly"]  = err > 0.15

        return df

    # ── Query methods ─────────────────────────────────────────

    def get_fleet_anomaly_summary(self) -> list[dict]:
        """One summary dict per loco: worst score, event count, top sensor."""
        if self._df is None or self._df.empty:
            return []

        results = []
        for locoid, group in self._df.groupby("locoid"):
            max_score = float(group["anomaly_score"].max())
            count_24h = int(group["anomaly_flag"].sum())

            # Find top anomalous sensor
            sensor_cols = [c for c in group.columns if c.endswith("_recon_error")]
            top_sensor  = "unknown"
            top_subsys  = "unknown"
            if sensor_cols:
                means     = group[sensor_cols].mean()
                top_col   = means.idxmax()
                top_sensor = top_col.replace("_recon_error", "")
                top_subsys = _sensor_to_subsystem(top_sensor)

            results.append({
                "locoid":            str(locoid),
                "max_anomaly_score": round(max_score, 4),
                "anomaly_count_24h": count_24h,
                "top_sensor":        top_sensor,
                "top_subsystem":     top_subsys,
            })

        return sorted(results, key=lambda x: -x["max_anomaly_score"])

    def get_top_anomaly_events(self, limit: int = 50) -> list[dict]:
        """Top N most anomalous individual events across the fleet."""
        if self._df is None or self._df.empty:
            return []

        anomalous = self._df[self._df["anomaly_flag"] == True].copy()
        if anomalous.empty:
            return []

        anomalous = anomalous.sort_values("anomaly_score", ascending=False).head(limit * 2)

        events = []
        for _, row in anomalous.head(limit).iterrows():
            # Find the worst sensor for this row
            sensor_err_cols = [c for c in row.index if c.endswith("_recon_error")]
            top_sensor = "unknown"
            actual     = 0.0
            expected   = 0.0

            if sensor_err_cols:
                errs = {c.replace("_recon_error", ""): row[c]
                        for c in sensor_err_cols if pd.notna(row[c])}
                if errs:
                    top_sensor = max(errs, key=errs.get)
                    actual     = float(row.get(top_sensor, 0) or 0)
                    # Synthetic expected = actual ± noise
                    err_val  = float(row.get(f"{top_sensor}_recon_error", 0) or 0)
                    expected = actual - err_val

            score = float(row["anomaly_score"])
            events.append({
                "locoid":         str(row["locoid"]),
                "timestamp":      str(row["devicetime"]),
                "sensor":         top_sensor,
                "sensor_label":   SENSOR_LABELS.get(top_sensor, top_sensor),
                "anomaly_score":  round(score, 4),
                "actual_value":   round(actual, 4),
                "expected_value": round(expected, 4),
                "subsystem":      _sensor_to_subsystem(top_sensor),
                "severity":       _score_to_severity(score),
            })

        return events

    def get_loco_anomaly_timeline(self, locoid: str, hours: int = 24) -> list[dict]:
        """Anomaly score timeline for one loco, resampled to 5-min intervals."""
        if self._df is None or self._df.empty:
            return []

        df = self._df[self._df["locoid"] == str(locoid)].copy()
        if df.empty:
            return []

        df = df.sort_values("devicetime")
        cutoff = df["devicetime"].max() - pd.Timedelta(hours=hours)
        df = df[df["devicetime"] >= cutoff].set_index("devicetime")

        subsys_cols = {s: f"anomaly_{s}" for s in ANOMALY_SENSOR_GROUPS
                       if f"anomaly_{s}" in df.columns}

        resample_cols = ["anomaly_score"] + list(subsys_cols.values())
        valid_cols = [c for c in resample_cols if c in df.columns]

        resampled = df[valid_cols].resample("5min").mean()

        result = []
        for ts, row in resampled.iterrows():
            result.append({
                "timestamp":     str(ts),
                "anomaly_score": round(float(row.get("anomaly_score", 0) or 0), 4),
                "subsystem_scores": {
                    s: round(float(row.get(f"anomaly_{s}", 0) or 0), 4)
                    for s in ANOMALY_SENSOR_GROUPS
                },
            })

        return result

    def get_sensor_anomaly(
        self, locoid: str, sensor: str, limit: int = 500
    ) -> list[dict]:
        """
        Actual vs reconstructed values for a specific sensor on one loco.
        Used by AnomalySensorChart.
        """
        if self._df is None or self._df.empty:
            return []

        err_col  = f"{sensor}_recon_error"
        flag_col = f"{sensor}_is_anomaly"

        if sensor not in self._df.columns or err_col not in self._df.columns:
            return []

        df = self._df[self._df["locoid"] == str(locoid)].copy()
        df = df.sort_values("devicetime").tail(limit)

        result = []
        for _, row in df.iterrows():
            actual = float(row.get(sensor, 0) or 0)
            err    = float(row.get(err_col, 0) or 0)
            result.append({
                "timestamp":     str(row["devicetime"]),
                "actual":        round(actual, 4),
                "reconstructed": round(actual - err, 4),
                "error":         round(err, 6),
                "is_anomaly":    bool(row.get(flag_col, False)),
            })

        return result


# ── Global singleton ─────────────────────────────────────────
anomaly_store = AnomalyStore()
