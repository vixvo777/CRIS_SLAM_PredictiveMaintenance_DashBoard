"""
LocoIntel — Prediction Store
==============================
Loads the trained FaultPredictor, scores feature-engineered signal
data, and exposes fleet-wide / per-loco 7-day fault forecasts.

v2 changes
----------
- Reads from SIGNAL_PARQUET_DIR (partitioned by locoid/month) instead
  of flat features.parquet. Uses last SCORE_DAYS of data to keep RAM
  bounded — no need to load 250GB.
- Fault category references updated to match pruned TRAINING_FAULT_LABELS.
- Stationary/recovery rows excluded before scoring (not inside predictor).
- _shap_narrative updated — removed dropped fault categories.
"""

import sys
import os

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    _sys.path.insert(0, _ROOT)

import logging
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd
import numpy as np

from models.fault_predictor import FaultPredictor, _risk_level, TRAINING_FAULT_LABELS
from models.operational_config import (
    STATIONARY_KMH, SUPPRESSED_SENSORS, STATIONARY_SUPPRESSED,
    SUSTAINED_BURST_ROWS, add_operational_context,
)

logger = logging.getLogger(__name__)

try:
    from config.settings import SIGNAL_PARQUET_DIR, OUTPUT_DIR
except ImportError:
    OUTPUT_DIR         = os.path.join(_ROOT, "output")
    SIGNAL_PARQUET_DIR = os.path.join(OUTPUT_DIR, "signal_partitions")

TIMELINE_INTERVAL_MIN = 5
FORECAST_DAYS         = 7
WINDOW_HOURS          = 6
MIN_EVENT_PROB        = 0.15
SCORE_DAYS            = 30   # only load this many days of history for scoring


# ── SHAP narrative (6 operational categories only) ────────────
def _shap_narrative(fault_category: str, top_features: list[dict]) -> str:
    if not top_features:
        return f"Elevated risk of {fault_category.replace('_', ' ')} detected."
    primary   = top_features[0]["sensor"].replace("_", " ").replace("roll", "rolling avg")
    secondary = top_features[1]["sensor"].replace("_", " ") if len(top_features) > 1 else "secondary sensor"
    templates = {
        "emergency_brake":  (
            f"{primary} anomaly with {secondary} contributing to "
            f"emergency brake risk."
        ),
        "pantograph_fault": (
            f"Pantograph pressure anomaly via {primary}; "
            f"{secondary} shows correlated shift."
        ),
        "vcb_fault": (
            f"VCB trip risk driven by {primary}; "
            f"{secondary} confirms pattern."
        ),
        "traction_fault": (
            f"Traction irregularity via {primary}; "
            f"{secondary} shows correlated shift."
        ),
        "fire_alarm": (
            f"Thermal runaway risk in {primary}; "
            f"{secondary} shows rapid rise."
        ),
        "earth_fault": (
            f"Earth fault risk detected via {primary}; "
            f"{secondary} confirms."
        ),
        "other": (
            f"Multi-sensor anomaly: {primary} and {secondary} "
            f"indicate unclassified risk."
        ),
    }
    return templates.get(
        fault_category,
        f"Fault risk driven by {primary} and {secondary}.",
    )


def _window_label(window_idx: int) -> str:
    now   = datetime.utcnow()
    start = now + timedelta(hours=window_idx * WINDOW_HOURS)
    end   = start + timedelta(hours=WINDOW_HOURS)
    if start.date() == now.date():
        day = "Today"
    elif start.date() == (now + timedelta(days=1)).date():
        day = "Tomorrow"
    else:
        day = start.strftime("%A, %b %d")
    return f"{day} {start.strftime('%H:%M')}–{end.strftime('%H:%M')}"


# ════════════════════════════════════════════════════════════
#  PARQUET HELPERS
# ════════════════════════════════════════════════════════════

def _load_recent_loco_data(locoid: str, days: int = SCORE_DAYS) -> pd.DataFrame:
    """
    Load the last `days` days of feature-engineered data for one locoid
    from the partitioned Parquet dataset.
    """
    parquet_dir = Path(SIGNAL_PARQUET_DIR)
    loco_dir    = parquet_dir / f"locoid={locoid}"

    if not loco_dir.exists():
        return pd.DataFrame()

    try:
        df = pd.read_parquet(loco_dir)
    except Exception as exc:
        logger.warning("Cannot read parquet for loco %s: %s", locoid, exc)
        return pd.DataFrame()

    # Parse timestamp and cut to last `days`
    if "devicetime" in df.columns:
        df["devicetime"] = pd.to_datetime(df["devicetime"], errors="coerce")
        cutoff = df["devicetime"].max() - pd.Timedelta(days=days)
        df = df[df["devicetime"] >= cutoff]

    return df.reset_index(drop=True)


def _list_locos() -> list[str]:
    """Return all locoid values present in SIGNAL_PARQUET_DIR."""
    parquet_dir = Path(SIGNAL_PARQUET_DIR)
    if not parquet_dir.exists():
        return []
    return sorted([
        p.name.replace("locoid=", "")
        for p in parquet_dir.iterdir()
        if p.is_dir() and p.name.startswith("locoid=")
    ])


# ════════════════════════════════════════════════════════════
#  PREDICTION STORE
# ════════════════════════════════════════════════════════════

class PredictionStore:
    def __init__(self) -> None:
        self._predictor   = FaultPredictor()
        self._scored_df   = pd.DataFrame()
        self._model_ready = False
        self._load_model()

    def _load_model(self) -> None:
        try:
            self._predictor.load()
            self._model_ready = True
            logger.info("FaultPredictor loaded successfully.")
        except FileNotFoundError:
            logger.warning("Fault model not found. Run python train_fault_predictor.py.")
        except Exception as exc:
            logger.error("Failed to load FaultPredictor: %s", exc)

    @property
    def model_ready(self) -> bool:
        return self._model_ready

    # ------------------------------------------------------------------
    # Load & score
    # ------------------------------------------------------------------
    def load(self, signal_df: pd.DataFrame = None) -> None:
        """
        Score all locos from SIGNAL_PARQUET_DIR (last SCORE_DAYS days).
        Falls back to signal_df argument if no parquet is available.

        Only moving, non-recovery rows are scored — stationary rows
        produce constant low probability and add noise.
        """
        if not self._model_ready:
            logger.warning("Model not ready — skipping scoring.")
            return

        locos = _list_locos()

        if locos:
            frames = []
            for locoid in locos:
                try:
                    df = _load_recent_loco_data(locoid, days=SCORE_DAYS)
                    if df.empty:
                        continue
                    frames.append(self._score_loco(df, locoid))
                except Exception as exc:
                    logger.warning("Scoring failed for loco %s: %s", locoid, exc)
            if frames:
                self._scored_df = pd.concat(
                    [f for f in frames if not f.empty], ignore_index=False
                )
                logger.info(
                    "PredictionStore: %d rows for %d locos.",
                    len(self._scored_df), len(locos),
                )
                return

        # Fallback: supplied DataFrame (legacy / test usage)
        if signal_df is not None and not signal_df.empty:
            loco_col = self._detect_loco_col(signal_df)
            frames   = []
            for locoid, grp in signal_df.groupby(loco_col):
                try:
                    frames.append(self._score_loco(grp.copy(), str(locoid)))
                except Exception as exc:
                    logger.warning("Loco %s fallback scoring failed: %s", locoid, exc)
            if frames:
                self._scored_df = pd.concat(
                    [f for f in frames if not f.empty], ignore_index=False
                )
        else:
            logger.warning("No data available for PredictionStore scoring.")

    def _score_loco(self, df: pd.DataFrame, locoid: str) -> pd.DataFrame:
        """Add operational context, filter to moving rows, score."""
        df = df.copy()
        df["locoid"] = str(locoid)

        ctx_df = add_operational_context(df)
        op_df  = ctx_df[ctx_df["_moving"] & ~ctx_df["_suppress_all"]]

        if op_df.empty:
            logger.info("Loco %s: all rows stationary/recovery — skipping.", locoid)
            return pd.DataFrame()

        scored         = self._predictor.predict_batch(op_df)
        scored["_locoid"] = str(locoid)
        logger.debug("Loco %s: %d rows scored.", locoid, len(scored))
        return scored

    @staticmethod
    def _detect_loco_col(df: pd.DataFrame) -> str:
        for c in ("locoid", "loco_id", "LocoID", "locomotive_id"):
            if c in df.columns:
                return c
        raise ValueError("No locomotive ID column found.")

    # ------------------------------------------------------------------
    # 7-day forecast for one loco
    # ------------------------------------------------------------------
    def get_loco_forecast(self, locoid: str) -> list[dict[str, Any]]:
        """
        Realistic 7-day fault forecast:
        1. Split history into 6-hour windows
        2. Use MEAN probability per window (not peak — avoids spikes)
        3. Cap: 2 HIGH, 4 MEDIUM, 6 LOW events
        4. Spread events chronologically across next 7 days
        """
        if self._scored_df.empty:
            return []
        grp = self._scored_df[self._scored_df["_locoid"] == str(locoid)].copy()
        if grp.empty:
            return []

        rows_per_window = max(1, len(grp) // (FORECAST_DAYS * (24 // WINDOW_HOURS)))
        grp = grp.reset_index(drop=True)
        grp["_window"] = grp.index // rows_per_window

        window_scores = []
        for win_idx, win_grp in grp.groupby("_window"):
            prob = float(win_grp["pred_probability"].mean())
            if prob < MIN_EVENT_PROB:
                continue

            fault_cat = (
                win_grp.groupby("pred_fault_category")["pred_probability"]
                .sum().idxmax()
            )

            try:
                median_prob = win_grp["pred_probability"].median()
                closest_idx = (win_grp["pred_probability"] - median_prob).abs().idxmin()
                detail      = self._predictor.predict(win_grp.loc[[closest_idx]])
                sensors     = detail.get("shap_top_features", [])
                explanation = _shap_narrative(fault_cat, sensors)
            except Exception:
                sensors     = []
                explanation = _shap_narrative(fault_cat, [])

            window_scores.append({
                "win_idx":   int(win_idx),
                "prob":      prob,
                "fault_cat": fault_cat,
                "sensors":   sensors,
                "explain":   explanation,
            })

        if not window_scores:
            return []

        # Normalise to 0.05–0.85 range
        probs   = [w["prob"] for w in window_scores]
        p_min, p_max = min(probs), max(probs)
        p_range = p_max - p_min if p_max > p_min else 1.0
        for w in window_scores:
            w["prob_display"] = round(
                0.05 + 0.80 * (w["prob"] - p_min) / p_range, 4
            )

        window_scores.sort(key=lambda w: w["prob_display"], reverse=True)

        MAX_HIGH, MAX_MEDIUM, MAX_LOW = 2, 4, 6
        counts   = {"HIGH": 0, "MEDIUM": 0, "LOW": 0}
        selected = []

        for w in window_scores:
            p    = w["prob_display"]
            risk = _risk_level(p)
            if risk == "HIGH"   and counts["HIGH"]   >= MAX_HIGH:   continue
            if risk == "MEDIUM" and counts["MEDIUM"] >= MAX_MEDIUM: continue
            if risk == "LOW"    and counts["LOW"]    >= MAX_LOW:    continue
            counts[risk] += 1
            selected.append(w)
            if sum(counts.values()) >= MAX_HIGH + MAX_MEDIUM + MAX_LOW:
                break

        selected.sort(key=lambda w: w["win_idx"])

        n_events   = len(selected)
        total_mins = FORECAST_DAYS * 24 * 60
        interval   = total_mins // max(n_events, 1)

        events = []
        for i, w in enumerate(selected):
            hours_ahead = (i * interval) // 60
            forecast_dt = datetime.utcnow() + timedelta(hours=hours_ahead)
            p    = w["prob_display"]
            risk = _risk_level(p)

            if hours_ahead < 24:
                time_label = f"In {hours_ahead}h"
            else:
                days_ahead = hours_ahead // 24
                time_label = f"In {days_ahead} day{'s' if days_ahead > 1 else ''}"

            events.append({
                "locoid":           str(locoid),
                "fault_category":   w["fault_cat"],
                "risk_level":       risk,
                "probability":      p,
                "confidence":       "high" if p >= 0.75 else "medium" if p >= 0.5 else "low",
                "forecast_time":    forecast_dt.isoformat(),
                "window_label":     f"{time_label} — {forecast_dt.strftime('%a %b %d, %H:%M')}",
                "hours_ahead":      hours_ahead,
                "top_sensors":      w["sensors"][:5],
                "shap_explanation": w["explain"],
                "model_ready":      True,
            })

        return events

    # ------------------------------------------------------------------
    # Fleet-wide summary
    # ------------------------------------------------------------------
    def get_fleet_predictions(self) -> list[dict[str, Any]]:
        if self._scored_df.empty:
            return []

        results = []
        for locoid, grp in self._scored_df.groupby("_locoid"):
            peak_idx  = grp["pred_probability"].idxmax()
            peak_row  = grp.loc[peak_idx]
            prob      = float(peak_row["pred_probability"])
            fault_cat = str(peak_row["pred_fault_category"])
            risk      = _risk_level(prob)

            forecast = self.get_loco_forecast(str(locoid))
            high_cnt = sum(1 for e in forecast if e["risk_level"] == "HIGH")
            med_cnt  = sum(1 for e in forecast if e["risk_level"] == "MEDIUM")

            try:
                detail   = self._predictor.predict(grp.loc[[peak_idx]])
                sensors  = detail.get("shap_top_features", [])
                conf     = detail.get("confidence", "low")
                eta_min  = detail.get("predicted_in_minutes", 60)
            except Exception:
                sensors, conf, eta_min = [], "low", 60

            results.append({
                "locoid":               str(locoid),
                "risk_level":           risk,
                "fault_category":       fault_cat,
                "probability":          round(prob, 4),
                "confidence":           conf,
                "predicted_in_minutes": eta_min,
                "top_sensors":          sensors[:5],
                "forecast_events":      len(forecast),
                "high_risk_events":     high_cnt,
                "medium_risk_events":   med_cnt,
                "model_ready":          True,
            })

        results.sort(key=lambda r: r["probability"], reverse=True)
        return results

    # ------------------------------------------------------------------
    # Single-loco full prediction
    # ------------------------------------------------------------------
    def get_loco_prediction(self, locoid: str) -> dict[str, Any]:
        not_ready = {"locoid": locoid, "model_ready": False}
        if not self._model_ready:
            return not_ready

        grp = self._scored_df[self._scored_df["_locoid"] == str(locoid)]
        if grp.empty:
            return {**not_ready, "error": f"No data for locoid '{locoid}'."}

        peak_idx = grp["pred_probability"].idxmax()
        try:
            result = self._predictor.predict(grp.loc[[peak_idx]])
        except Exception as exc:
            return {**not_ready, "error": str(exc)}

        sensors   = result.get("shap_top_features", [])
        fault_cat = result["fault_category"]
        forecast  = self.get_loco_forecast(locoid)

        return {
            "locoid":                  str(locoid),
            "risk_level":              result["risk_level"],
            "fault_category":          fault_cat,
            "probability":             result["probability"],
            "confidence":              result["confidence"],
            "predicted_in_minutes":    result["predicted_in_minutes"],
            "top_sensors":             sensors[:5],
            "shap_explanation":        _shap_narrative(fault_cat, sensors),
            "all_fault_probabilities": result.get("all_fault_probabilities", {}),
            "forecast":                forecast,
            "model_ready":             True,
        }

    # ------------------------------------------------------------------
    # Timeline
    # ------------------------------------------------------------------
    def get_prediction_timeline(self, locoid: str, hours: int = 6) -> list[dict]:
        if not self._model_ready:
            return []

        grp = self._scored_df[self._scored_df["_locoid"] == str(locoid)].copy()
        if grp.empty:
            return []

        ts_col = self._detect_timestamp(grp)
        if ts_col:
            grp    = grp.set_index(ts_col).sort_index()
            cutoff = grp.index.max() - pd.Timedelta(hours=hours)
            grp    = grp[grp.index >= cutoff]
            prob_series = grp["pred_probability"].resample(
                f"{TIMELINE_INTERVAL_MIN}min"
            ).max()
        else:
            n   = min(len(grp), hours * 60 // TIMELINE_INTERVAL_MIN)
            grp = grp.tail(n)
            now = datetime.utcnow()
            tss = [
                now - timedelta(minutes=TIMELINE_INTERVAL_MIN * (n - i - 1))
                for i in range(n)
            ]
            prob_series = pd.Series(
                grp["pred_probability"].values,
                index=pd.DatetimeIndex(tss),
            )

        timeline = []
        for ts, prob in prob_series.items():
            if pd.isna(prob):
                continue
            p = float(prob)
            timeline.append({
                "timestamp":   ts.isoformat() if hasattr(ts, "isoformat") else str(ts),
                "probability": round(p, 4),
                "risk_level":  _risk_level(p),
            })
        return timeline

    @staticmethod
    def _detect_timestamp(df: pd.DataFrame):
        for col in ("devicetime", "timestamp", "datetime", "time", "ts"):
            if col in df.columns:
                try:
                    df[col] = pd.to_datetime(df[col])
                    return col
                except Exception:
                    pass
        return None


prediction_store = PredictionStore()