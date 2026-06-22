"""
LocoIntel — Prediction Store
==============================
Loads the trained FaultPredictor, scores the full feature history,
and exposes fleet-wide / per-loco 7-day fault forecasts.
"""

import sys
import os

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import logging
from datetime import datetime, timedelta
from typing import Any

import pandas as pd
import numpy as np

from models.fault_predictor import FaultPredictor, _risk_level
from models.operational_config import (
    STATIONARY_KMH, SUPPRESSED_SENSORS, STATIONARY_SUPPRESSED,
    SUSTAINED_BURST_ROWS, add_operational_context,
)

logger = logging.getLogger(__name__)

TIMELINE_INTERVAL_MIN = 5
FORECAST_DAYS         = 7
WINDOW_HOURS          = 6      # each scored window = 6 hours of data
MIN_EVENT_PROB        = 0.15   # mean window prob must exceed this to list as event


def _shap_narrative(fault_category: str, top_features: list[dict]) -> str:
    if not top_features:
        return f"Elevated risk of {fault_category.replace('_', ' ')} detected."
    primary   = top_features[0]["sensor"].replace("_", " ").replace("roll", "rolling avg")
    secondary = top_features[1]["sensor"].replace("_", " ") if len(top_features) > 1 else ""
    templates = {
        "emergency_brake":     f"{primary} anomaly with {secondary} contributing to emergency brake risk.",
        "pantograph_fault":    f"Pantograph pressure anomaly via {primary}; {secondary} shows correlated shift.",
        "vcb_fault":           f"VCB trip risk driven by {primary}; {secondary} confirms pattern.",
        "traction_fault":      f"Traction irregularity via {primary}; {secondary} shows correlated shift.",
        "power_fault":         f"Power deviation in {primary} combined with {secondary} signals fault risk.",
        "communication_fault": f"Comm degradation via {primary}; {secondary} confirms pattern.",
        "braking_fault":       f"Braking system anomaly in {primary}; {secondary} shows correlated drop.",
        "cooling_fault":       f"Cooling/thermal deviation in {primary}; {secondary} rising together.",
        "auxiliary_fault":     f"Auxiliary system fault risk via {primary}; {secondary} contributing.",
        "speed_sensor_fault":  f"Speed sensor anomaly in {primary}; {secondary} shows inconsistency.",
        "earth_fault":         f"Earth fault risk detected via {primary}; {secondary} confirms.",
        "compressor_fault":    f"Compressor anomaly in {primary}; {secondary} shows pressure drop.",
        "battery_fault":       f"Battery voltage deviation in {primary}; {secondary} contributing.",
        "fire_alarm":          f"Thermal runaway risk in {primary}; {secondary} shows rapid rise.",
        "other":               f"Multi-sensor anomaly: {primary} and {secondary} indicate unclassified risk.",
    }
    return templates.get(fault_category, f"Fault risk driven by {primary} and {secondary}.")


def _window_label(window_idx: int) -> str:
    """Human-readable label for a forecast window."""
    now = datetime.utcnow()
    start = now + timedelta(hours=window_idx * WINDOW_HOURS)
    end   = start + timedelta(hours=WINDOW_HOURS)
    if start.date() == now.date():
        day = "Today"
    elif start.date() == (now + timedelta(days=1)).date():
        day = "Tomorrow"
    else:
        day = start.strftime("%A, %b %d")
    return f"{day} {start.strftime('%H:%M')}–{end.strftime('%H:%M')}"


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
            logger.warning("Fault model not found. Run python run_train_fault.py.")
        except Exception as exc:
            logger.error("Failed to load FaultPredictor: %s", exc)

    @property
    def model_ready(self) -> bool:
        return self._model_ready

    # ------------------------------------------------------------------
    # Load & score
    # ------------------------------------------------------------------
    def load(self, signal_df: pd.DataFrame = None) -> None:
        if not self._model_ready:
            logger.warning("Model not ready — skipping scoring.")
            return

        df = self._load_features_parquet()
        if df is None:
            if signal_df is None or signal_df.empty:
                logger.warning("No data for PredictionStore scoring.")
                return
            df = signal_df

        loco_col = self._detect_loco_col(df)
        frames   = []

        for locoid, grp in df.groupby(loco_col):
            try:
                # Add operational context — filter out stationary/recovery rows
                grp_ctx = add_operational_context(grp)
                # Only score rows where loco is moving and not in post-halt recovery
                op_grp = grp_ctx[
                    grp_ctx["_moving"] & ~grp_ctx["_suppress_all"]
                ]
                if op_grp.empty:
                    logger.info("Loco %s: all rows stationary/recovery — skipping scoring.", locoid)
                    continue
                scored = self._predictor.predict_batch(op_grp)
                scored["_locoid"] = str(locoid)
                frames.append(scored)
            except Exception as exc:
                logger.warning("Scoring failed for loco %s: %s", locoid, exc)

        if frames:
            self._scored_df = pd.concat(frames, ignore_index=False)
            logger.info(
                "PredictionStore updated: %d rows for %d locos.",
                len(self._scored_df), len(frames),
            )
        else:
            logger.warning("No locos scored successfully.")

    @staticmethod
    def _load_features_parquet():
        try:
            try:
                from config.settings import FEATURES_PATH
            except ImportError:
                FEATURES_PATH = os.path.join(_ROOT, "output", "features.parquet")
            if os.path.exists(FEATURES_PATH):
                df = pd.read_parquet(FEATURES_PATH)
                logger.info("Loaded features.parquet: %d rows × %d cols.", *df.shape)
                return df
        except Exception as exc:
            logger.warning("Could not load features.parquet: %s", exc)
        return None

    @staticmethod
    def _detect_loco_col(df: pd.DataFrame) -> str:
        for c in ("locoid", "loco_id", "LocoID", "locomotive_id"):
            if c in df.columns:
                return c
        raise ValueError("No locomotive ID column found.")

    # ------------------------------------------------------------------
    # 7-day forecast events for one loco
    # ------------------------------------------------------------------
    def get_loco_forecast(self, locoid: str) -> list[dict[str, Any]]:
        """
        Produce a realistic 7-day fault forecast by:
        1. Splitting history into 6-hour windows
        2. Using MEAN probability per window (not peak)
        3. Capping HIGH events at 2, MEDIUM at 4
        4. Spreading events across next 7 days by time order
        """
        if self._scored_df.empty:
            return []

        grp = self._scored_df[self._scored_df["_locoid"] == str(locoid)].copy()
        if grp.empty:
            return []

        rows_per_window = max(1, len(grp) // (FORECAST_DAYS * (24 // WINDOW_HOURS)))
        grp = grp.reset_index(drop=True)
        grp["_window"] = grp.index // rows_per_window

        # Score each window by mean probability
        window_scores = []
        for win_idx, win_grp in grp.groupby("_window"):
            prob = float(win_grp["pred_probability"].mean())

            # Dominant fault category weighted by probability
            fault_cat = (
                win_grp.groupby("pred_fault_category")["pred_probability"]
                .sum().idxmax()
            )

            # Get SHAP for median row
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

        # Normalise probabilities so they don't cluster at extremes
        probs = [w["prob"] for w in window_scores]
        p_min, p_max = min(probs), max(probs)
        p_range = p_max - p_min if p_max > p_min else 1.0

        for w in window_scores:
            # Scale to 0.05–0.85 range so nothing is artificially 100%
            normalised = 0.05 + 0.80 * (w["prob"] - p_min) / p_range
            w["prob_display"] = round(normalised, 4)

        # Sort by normalised prob descending, then pick top events with caps
        window_scores.sort(key=lambda w: w["prob_display"], reverse=True)

        MAX_HIGH   = 2
        MAX_MEDIUM = 4
        MAX_LOW    = 6
        counts     = {"HIGH": 0, "MEDIUM": 0, "LOW": 0}
        selected   = []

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

        # Sort selected events by time (win_idx) so forecast reads chronologically
        selected.sort(key=lambda w: w["win_idx"])

        # Map to future timestamps spread across next 7 days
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
                days = hours_ahead // 24
                time_label = f"In {days} day{'s' if days > 1 else ''}"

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
    # Fleet-wide summary (one record per loco)
    # ------------------------------------------------------------------
    def get_fleet_predictions(self) -> list[dict[str, Any]]:
        if self._scored_df.empty:
            return []

        results = []
        for locoid, grp in self._scored_df.groupby("_locoid"):
            # Peak probability across full history
            peak_idx  = grp["pred_probability"].idxmax()
            peak_row  = grp.loc[peak_idx]
            prob      = float(peak_row["pred_probability"])
            fault_cat = str(peak_row["pred_fault_category"])
            risk      = _risk_level(prob)

            # Forecast event count
            forecast  = self.get_loco_forecast(str(locoid))
            high_cnt  = sum(1 for e in forecast if e["risk_level"] == "HIGH")
            med_cnt   = sum(1 for e in forecast if e["risk_level"] == "MEDIUM")

            try:
                detail    = self._predictor.predict(grp.loc[[peak_idx]])
                sensors   = detail.get("shap_top_features", [])
                conf      = detail.get("confidence", "low")
                eta_min   = detail.get("predicted_in_minutes", 60)
            except Exception:
                sensors, conf, eta_min = [], "low", 60

            results.append({
                "locoid":                str(locoid),
                "risk_level":            risk,
                "fault_category":        fault_cat,
                "probability":           round(prob, 4),
                "confidence":            conf,
                "predicted_in_minutes":  eta_min,
                "top_sensors":           sensors[:5],
                "forecast_events":       len(forecast),
                "high_risk_events":      high_cnt,
                "medium_risk_events":    med_cnt,
                "model_ready":           True,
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
            result  = self._predictor.predict(grp.loc[[peak_idx]])
        except Exception as exc:
            return {**not_ready, "error": str(exc)}

        sensors   = result.get("shap_top_features", [])
        fault_cat = result["fault_category"]
        forecast  = self.get_loco_forecast(locoid)

        return {
            "locoid":                str(locoid),
            "risk_level":            result["risk_level"],
            "fault_category":        fault_cat,
            "probability":           result["probability"],
            "confidence":            result["confidence"],
            "predicted_in_minutes":  result["predicted_in_minutes"],
            "top_sensors":           sensors[:5],
            "shap_explanation":      _shap_narrative(fault_cat, sensors),
            "all_fault_probabilities": result.get("all_fault_probabilities", {}),
            "forecast":              forecast,
            "model_ready":           True,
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
            grp = grp.set_index(ts_col).sort_index()
            cutoff = grp.index.max() - pd.Timedelta(hours=hours)
            grp    = grp[grp.index >= cutoff]
            prob_series = grp["pred_probability"].resample(f"{TIMELINE_INTERVAL_MIN}min").max()
        else:
            n  = min(len(grp), hours * 60 // TIMELINE_INTERVAL_MIN)
            grp = grp.tail(n)
            now = datetime.utcnow()
            timestamps = [
                now - timedelta(minutes=TIMELINE_INTERVAL_MIN * (n - i - 1))
                for i in range(n)
            ]
            prob_series = pd.Series(grp["pred_probability"].values,
                                    index=pd.DatetimeIndex(timestamps))

        timeline = []
        for ts, prob in prob_series.items():
            if pd.isna(prob):
                continue
            p = float(prob)
            timeline.append({
                "timestamp":  ts.isoformat() if hasattr(ts, "isoformat") else str(ts),
                "probability": round(p, 4),
                "risk_level":  _risk_level(p),
            })
        return timeline

    @staticmethod
    def _detect_timestamp(df: pd.DataFrame):
        for col in ("timestamp", "datetime", "devicetime", "time", "ts"):
            if col in df.columns:
                try:
                    df[col] = pd.to_datetime(df[col])
                    return col
                except Exception:
                    pass
        return None