"""
LocoIntel — Fault Predictor
============================
LightGBM multi-class fault classifier with SHAP explanations.
Predicts which of the 6 operational fault categories will occur
in the next 30–60 minutes.

v2 changes
----------
- FAULT_LABELS pruned to 6 operational categories + normal + other.
  "other" is excluded from training — only used as a catch-all label.
- Feature columns selected from feature_engineering.py output:
  _roll*, _delta*, health_*, fault_rate*, speed_accel,
  hour_sin, hour_cos, day_of_week.
- Model loads from SIGNAL_PARQUET_DIR (last 30 days) not features.parquet.
- predict_batch() skips stationary rows upstream; no internal filter needed.
"""

import sys
import os

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import json
import logging
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

from models.fault_categories import FAULT_LABELS, TRAINING_FAULT_LABELS, categorise_fault

# ── Feature keywords (matches feature_engineering.py output) ──
FEATURE_KEYWORDS = [
    "_roll",          # rolling mean/std: {sensor}_roll{window}_{mean|std}
    "_delta",         # rate-of-change: {sensor}_delta1, delta5
    "health_",        # health_thermal, health_electrical, health_braking, etc.
    "fault_rate",     # fault_rate_1min, _5min, _30min
    "speed_accel",    # speed_accel
    "hour_sin",       # temporal
    "hour_cos",
    "day_of_week",
    "is_stopped",     # speed features
    "is_coasting",
    "harsh_brake",
    "faultnum_dev",   # faultnum_deviation
]

MODEL_DIR = Path(_ROOT) / "output" / "fault_model"

RISK_THRESHOLDS = {"HIGH": 0.60, "MEDIUM": 0.30}


def _risk_level(prob: float) -> str:
    if prob >= RISK_THRESHOLDS["HIGH"]:   return "HIGH"
    if prob >= RISK_THRESHOLDS["MEDIUM"]: return "MEDIUM"
    return "LOW"


def _confidence_label(prob: float) -> str:
    if prob >= 0.75: return "high"
    if prob >= 0.50: return "medium"
    return "low"


def _select_feature_cols(df: pd.DataFrame) -> list[str]:
    """Return feature columns matching LocoIntel naming conventions."""
    return [c for c in df.columns if any(kw in c for kw in FEATURE_KEYWORDS)]


# ════════════════════════════════════════════════════════════
#  FAULT PREDICTOR
# ════════════════════════════════════════════════════════════

class FaultPredictor:
    """
    LightGBM-based multi-class fault predictor.

    Predicts across 6 operational fault categories:
        emergency_brake, pantograph_fault, vcb_fault,
        traction_fault, fire_alarm, earth_fault

    "normal" and "other" are excluded from the prediction target.
    The model predicts the probability of each fault category
    occurring within the next 30–60 minutes.
    """

    def __init__(self) -> None:
        self.model            = None
        self.ovr_models: dict = {}
        self.feature_list:    list[str] = []
        self.shap_explainer   = None
        self.label_encoder    = None
        self._is_loaded       = False

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------
    def train(self, labeled_df: pd.DataFrame) -> None:
        """
        Train multi-class LightGBM + one-vs-rest models for each
        operational fault category.

        Parameters
        ----------
        labeled_df : DataFrame with a 'label' column containing values
            from TRAINING_FAULT_LABELS + "normal".
            "other" rows must be excluded BEFORE calling this method
            (done in train_fault_predictor.py).
        """
        try:
            import lightgbm as lgb
            import shap
            from sklearn.preprocessing import LabelEncoder
        except ImportError as exc:
            raise ImportError(
                "Run: pip install lightgbm shap imbalanced-learn"
            ) from exc

        logger.info("FaultPredictor training …")

        # ── Feature selection ─────────────────────────────────
        self.feature_list = _select_feature_cols(labeled_df)
        if not self.feature_list:
            raise ValueError(
                "No feature columns found. Ensure pipeline has run and "
                "SIGNAL_PARQUET_DIR contains feature-engineered data."
            )
        logger.info("Features: %d columns", len(self.feature_list))

        X     = labeled_df[self.feature_list].copy()
        y_raw = labeled_df["label"].copy()

        # ── Label encoding ────────────────────────────────────
        # Only encode labels present in training data
        present_labels = sorted(y_raw.unique())
        logger.info("Training labels: %s", present_labels)
        self.label_encoder = LabelEncoder()
        self.label_encoder.fit(present_labels)
        y = self.label_encoder.transform(y_raw)

        # ── Multi-class model ─────────────────────────────────
        logger.info("Fitting multi-class LightGBM …")
        self.model = lgb.LGBMClassifier(
            n_estimators    = 500,
            learning_rate   = 0.05,
            num_leaves      = 31,
            min_child_samples = 5,
            class_weight    = "balanced",
            objective       = "multiclass",
            num_class       = len(present_labels),
            n_jobs          = -1,
            random_state    = 42,
            verbose         = -1,
            reg_alpha       = 0.1,
            reg_lambda      = 0.1,
        )
        self.model.fit(X, y)

        # ── One-vs-rest per operational fault category ────────
        logger.info("Fitting OvR models …")
        for fault in TRAINING_FAULT_LABELS:
            if fault not in y_raw.values:
                logger.warning("  OvR skip %s — not in training data", fault)
                continue
            y_binary = (y_raw == fault).astype(int)
            ovr = lgb.LGBMClassifier(
                n_estimators  = 300,
                learning_rate = 0.05,
                num_leaves    = 31,
                class_weight  = "balanced",
                objective     = "binary",
                n_jobs        = -1,
                random_state  = 42,
                verbose       = -1,
            )
            ovr.fit(X, y_binary)
            self.ovr_models[fault] = ovr
            logger.info("  OvR trained: %s", fault)

        # ── SHAP explainer ────────────────────────────────────
        logger.info("Building SHAP TreeExplainer …")
        self.shap_explainer = shap.TreeExplainer(self.model)

        self._save()
        self._is_loaded = True
        logger.info("FaultPredictor training complete → %s", MODEL_DIR)

    def _save(self) -> None:
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        with open(MODEL_DIR / "model.pkl", "wb") as f:
            pickle.dump(
                {
                    "model":         self.model,
                    "ovr_models":    self.ovr_models,
                    "shap_explainer": self.shap_explainer,
                    "label_encoder": self.label_encoder,
                },
                f,
            )
        with open(MODEL_DIR / "feature_list.json", "w") as f:
            json.dump(self.feature_list, f, indent=2)
        logger.info("Saved model.pkl + feature_list.json → %s", MODEL_DIR)

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------
    def load(self) -> None:
        model_path = MODEL_DIR / "model.pkl"
        feat_path  = MODEL_DIR / "feature_list.json"

        if not model_path.exists():
            raise FileNotFoundError(
                f"Fault model not found at {model_path}. "
                "Run python train_fault_predictor.py first."
            )

        with open(model_path, "rb") as f:
            bundle = pickle.load(f)

        self.model          = bundle["model"]
        self.ovr_models     = bundle["ovr_models"]
        self.shap_explainer = bundle["shap_explainer"]
        self.label_encoder  = bundle["label_encoder"]

        with open(feat_path) as f:
            self.feature_list = json.load(f)

        self._is_loaded = True
        logger.info("FaultPredictor loaded from %s", MODEL_DIR)

    # ------------------------------------------------------------------
    # Single-row prediction
    # ------------------------------------------------------------------
    def predict(self, signal_row_df: pd.DataFrame) -> dict[str, Any]:
        """
        Predict fault probability for the next 30–60 minutes.

        Parameters
        ----------
        signal_row_df : Single-row DataFrame (latest sensor snapshot).

        Returns
        -------
        dict: fault_category, probability, confidence, risk_level,
              shap_top_features, predicted_in_minutes, all_fault_probabilities
        """
        self._assert_loaded()

        row         = self._align_features(signal_row_df).iloc[[0]]
        proba_multi = self.model.predict_proba(row)[0]

        seen_labels = self.label_encoder.inverse_transform(self.model.classes_)
        seen_proba  = {lbl: float(proba_multi[i]) for i, lbl in enumerate(seen_labels)}

        # All canonical labels (unseen ones default to 0.0)
        all_labels  = list(self.label_encoder.classes_)
        fault_proba = {lbl: seen_proba.get(lbl, 0.0) for lbl in all_labels}

        # Best operational fault (exclude normal)
        fault_only = {
            k: v for k, v in fault_proba.items()
            if k in TRAINING_FAULT_LABELS
        }
        if not fault_only:
            fault_only = {k: v for k, v in fault_proba.items() if k != "normal"}

        best_fault = max(fault_only, key=fault_only.get)
        best_prob  = fault_only[best_fault]

        # Prefer OvR probability (better calibrated for binary)
        if best_fault in self.ovr_models:
            ovr_prob  = float(self.ovr_models[best_fault].predict_proba(row)[0][1])
            best_prob = max(best_prob, ovr_prob)

        shap_features       = self._top_shap_features(row, best_fault, signal_row_df)
        predicted_in_minutes = 30 if best_prob >= RISK_THRESHOLDS["HIGH"] else 60

        return {
            "fault_category":          best_fault,
            "probability":             round(best_prob, 4),
            "confidence":              _confidence_label(best_prob),
            "risk_level":              _risk_level(best_prob),
            "shap_top_features":       shap_features,
            "predicted_in_minutes":    predicted_in_minutes,
            "all_fault_probabilities": {k: round(v, 4) for k, v in fault_proba.items()},
        }

    # ------------------------------------------------------------------
    # Batch prediction
    # ------------------------------------------------------------------
    def predict_batch(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Score a DataFrame in one pass.

        Adds columns:
            pred_fault_category, pred_probability,
            pred_confidence, pred_risk_level
        """
        self._assert_loaded()

        X            = self._align_features(df)
        proba_matrix = self.model.predict_proba(X)

        seen_labels = self.label_encoder.inverse_transform(self.model.classes_)
        all_labels  = list(self.label_encoder.classes_)

        results = pd.DataFrame(0.0, index=df.index, columns=all_labels)
        for col_idx, label in enumerate(seen_labels):
            results[label] = proba_matrix[:, col_idx]

        # Best operational fault per row
        fault_cols = [c for c in all_labels if c in TRAINING_FAULT_LABELS]
        if not fault_cols:
            fault_cols = [c for c in all_labels if c != "normal"]

        results["pred_fault_category"] = results[fault_cols].idxmax(axis=1)
        results["pred_probability"]    = results[fault_cols].max(axis=1)
        results["pred_risk_level"]     = results["pred_probability"].map(_risk_level)
        results["pred_confidence"]     = results["pred_probability"].map(_confidence_label)

        out = df.copy()
        for col in ["pred_fault_category", "pred_probability",
                    "pred_risk_level", "pred_confidence"]:
            out[col] = results[col].values
        return out

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _assert_loaded(self) -> None:
        if not self._is_loaded:
            raise RuntimeError("Model not loaded. Call load() or train() first.")

    def _align_features(self, df: pd.DataFrame) -> pd.DataFrame:
        missing = [c for c in self.feature_list if c not in df.columns]
        if missing:
            logger.warning("Filling %d missing feature cols with 0.", len(missing))
        return df.reindex(columns=self.feature_list, fill_value=0.0).astype(float)

    def _top_shap_features(
        self,
        row_aligned:  pd.DataFrame,
        fault_category: str,
        original_row: pd.DataFrame,
        top_n:        int = 5,
    ) -> list[dict[str, Any]]:
        try:
            shap_vals   = self.shap_explainer.shap_values(row_aligned)
            seen_labels = list(self.label_encoder.inverse_transform(self.model.classes_))

            if fault_category not in seen_labels:
                class_pos = 0
            else:
                class_pos = seen_labels.index(fault_category)

            if isinstance(shap_vals, list):
                vals = shap_vals[class_pos][0]
            else:
                vals = shap_vals[0, :, class_pos]

            top_idx = np.argsort(np.abs(vals))[::-1][:top_n]
            result  = []
            for idx in top_idx:
                feat_name = self.feature_list[idx]
                raw_val   = (
                    float(original_row[feat_name].iloc[0])
                    if feat_name in original_row.columns else 0.0
                )
                result.append({
                    "sensor":        feat_name,
                    "impact":        round(float(vals[idx]), 4),
                    "current_value": round(raw_val, 4),
                })
            return result
        except Exception as exc:
            logger.warning("SHAP computation failed: %s", exc)
            return []