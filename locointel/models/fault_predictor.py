"""
LocoIntel — Fault Predictor
============================
LightGBM multi-class fault classifier with SHAP explanations.
Predicts fault category and probability for the next 30/60 minutes.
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

# ---------------------------------------------------------------------------
# Constants — only faults that STOP or critically impair the loco
# ---------------------------------------------------------------------------
from models.fault_categories import categorise_fault

FAULT_LABELS = [
    "normal",
    "emergency_brake",   # VCD/vigilance emergency brake — loco halts
    "vcb_fault",         # VCB trip — power cut, loco stops
    "pantograph_fault",  # Panto pressure loss — power cut
    "traction_fault",    # Traction cutout — loco loses traction
    "earth_fault",       # Earth fault — safety shutdown
    "fire_alarm",        # Fire/smoke — emergency stop
]

# Faults excluded from prediction (come-and-go, no speed impact)
IGNORED_FAULT_LABELS = frozenset({
    "braking_fault",
    "cooling_fault",
    "auxiliary_fault",
    "communication_fault",
    "speed_sensor_fault",
    "battery_fault",
    "power_fault",
    "other",
})

FEATURE_KEYWORDS = [
    "_roll",
    "_delta",
    "health_",
    "fault_rate",
    "speed_accel",
    "hour_sin",
    "hour_cos",
    "day_of_week",
]

MODEL_DIR = Path(_ROOT) / "output" / "fault_model"

RISK_THRESHOLDS = {"HIGH": 0.6, "MEDIUM": 0.3}  # >= HIGH  # >= MEDIUM


def _risk_level(prob: float) -> str:
    if prob >= RISK_THRESHOLDS["HIGH"]:
        return "HIGH"
    if prob >= RISK_THRESHOLDS["MEDIUM"]:
        return "MEDIUM"
    return "LOW"


def _confidence_label(prob: float) -> str:
    if prob >= 0.75:
        return "high"
    if prob >= 0.5:
        return "medium"
    return "low"


def _select_feature_cols(df: pd.DataFrame) -> list[str]:
    """Return all columns matching LocoIntel feature naming conventions."""
    return [
        c
        for c in df.columns
        if any(kw in c for kw in FEATURE_KEYWORDS)
    ]


# ---------------------------------------------------------------------------
# FaultPredictor
# ---------------------------------------------------------------------------
class FaultPredictor:
    """
    LightGBM-based multi-class fault predictor for railway locomotives.

    Workflow
    --------
    1.  train(labeled_df)       — fit model, save artefacts
    2.  load()                  — restore artefacts from disk
    3.  predict(signal_row_df)  — single-row inference
    4.  predict_batch(df)       — scored DataFrame
    """

    def __init__(self) -> None:
        self.model = None          # LGBMClassifier (multi-class)
        self.ovr_models: dict = {} # one-vs-rest per fault category
        self.feature_list: list[str] = []
        self.shap_explainer = None
        self.label_encoder = None
        self._is_loaded = False

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------
    def train(self, labeled_df: pd.DataFrame) -> None:
        """
        Train multi-class LightGBM classifier plus one-vs-rest models.

        Parameters
        ----------
        labeled_df : DataFrame with a 'label' column
            (normal / emergency_brake / traction_fault /
             power_fault / communication_fault / other)
            plus all feature columns produced by feature_engineering.py.
        """
        try:
            import lightgbm as lgb
            import shap
            from sklearn.preprocessing import LabelEncoder
        except ImportError as exc:
            raise ImportError(
                "Run: pip install lightgbm shap imbalanced-learn"
            ) from exc

        logger.info("Starting FaultPredictor training …")

        # ---- feature selection ----
        self.feature_list = _select_feature_cols(labeled_df)
        if not self.feature_list:
            raise ValueError(
                "No feature columns found. Ensure feature_engineering.py "
                "has been run and output/features.parquet exists."
            )
        logger.info("Using %d features.", len(self.feature_list))

        X = labeled_df[self.feature_list].copy()
        y_raw = labeled_df["label"].copy()

        # ---- encode labels (only classes present in training data) ----
        present_labels = sorted(y_raw.unique())
        logger.info("Classes in training data: %s", present_labels)
        self.label_encoder = LabelEncoder()
        self.label_encoder.fit(present_labels)
        y = self.label_encoder.transform(y_raw)

        # ---- multi-class model ----
        logger.info("Fitting multi-class LightGBM …")
        self.model = lgb.LGBMClassifier(
            n_estimators=500,
            learning_rate=0.05,
            num_leaves=31,
            min_child_samples=5,
            class_weight="balanced",
            objective="multiclass",
            num_class=len(present_labels),
            n_jobs=-1,
            random_state=42,
            verbose=-1,
            reg_alpha=0.1,
            reg_lambda=0.1,
        )
        self.model.fit(X, y)

        # ---- one-vs-rest models ----
        logger.info("Fitting one-vs-rest models for each fault category …")
        for fault in FAULT_LABELS:
            if fault == "normal":
                continue
            y_binary = (y_raw == fault).astype(int)
            ovr = lgb.LGBMClassifier(
                n_estimators=300,
                learning_rate=0.05,
                num_leaves=31,
                class_weight="balanced",
                objective="binary",
                n_jobs=-1,
                random_state=42,
                verbose=-1,
            )
            ovr.fit(X, y_binary)
            self.ovr_models[fault] = ovr
            logger.info("  OvR trained: %s", fault)

        # ---- SHAP explainer ----
        logger.info("Building SHAP TreeExplainer …")
        self.shap_explainer = shap.TreeExplainer(self.model)

        # ---- persist ----
        self._save()
        self._is_loaded = True
        logger.info("FaultPredictor training complete. Artefacts saved to %s", MODEL_DIR)

    def _save(self) -> None:
        MODEL_DIR.mkdir(parents=True, exist_ok=True)

        with open(MODEL_DIR / "model.pkl", "wb") as f:
            pickle.dump(
                {
                    "model": self.model,
                    "ovr_models": self.ovr_models,
                    "shap_explainer": self.shap_explainer,
                    "label_encoder": self.label_encoder,
                },
                f,
            )

        with open(MODEL_DIR / "feature_list.json", "w") as f:
            json.dump(self.feature_list, f, indent=2)

        logger.info("Saved model.pkl and feature_list.json.")

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------
    def load(self) -> None:
        """Load saved model artefacts from output/fault_model/."""
        model_path = MODEL_DIR / "model.pkl"
        feat_path = MODEL_DIR / "feature_list.json"

        if not model_path.exists():
            raise FileNotFoundError(
                f"Model not found at {model_path}. "
                "Run python run_train_fault.py first."
            )

        with open(model_path, "rb") as f:
            bundle = pickle.load(f)

        self.model = bundle["model"]
        self.ovr_models = bundle["ovr_models"]
        self.shap_explainer = bundle["shap_explainer"]
        self.label_encoder = bundle["label_encoder"]

        with open(feat_path) as f:
            self.feature_list = json.load(f)

        self._is_loaded = True
        logger.info("FaultPredictor loaded from %s", MODEL_DIR)

    # ------------------------------------------------------------------
    # Single-row prediction
    # ------------------------------------------------------------------
    def predict(self, signal_row_df: pd.DataFrame) -> dict[str, Any]:
        """
        Predict fault probability for the next 30/60 minutes.

        Parameters
        ----------
        signal_row_df : DataFrame with exactly one row (latest sensor snapshot).

        Returns
        -------
        dict with keys: fault_category, probability, confidence,
                        risk_level, shap_top_features, predicted_in_minutes
        """
        self._assert_loaded()

        row = self._align_features(signal_row_df).iloc[[0]]
        proba_multi = self.model.predict_proba(row)[0]  # shape (n_seen_classes,)

        # Map model output (seen classes only) back to string labels.
        # LightGBM only returns columns for classes present in training data.
        seen_labels = self.label_encoder.inverse_transform(self.model.classes_)
        seen_proba = {lbl: float(proba_multi[i]) for i, lbl in enumerate(seen_labels)}

        # Fill all 6 canonical labels, defaulting unseen ones to 0.0
        all_labels = list(self.label_encoder.classes_)
        fault_proba = {lbl: seen_proba.get(lbl, 0.0) for lbl in all_labels}

        # Best non-normal fault
        fault_only = {k: v for k, v in fault_proba.items() if k != "normal"}
        best_fault = max(fault_only, key=fault_only.get)
        best_prob = fault_only[best_fault]

        # Prefer OvR probability when available (more calibrated for binary)
        if best_fault in self.ovr_models:
            ovr_prob = float(
                self.ovr_models[best_fault].predict_proba(row)[0][1]
            )
            best_prob = max(best_prob, ovr_prob)

        shap_features = self._top_shap_features(row, best_fault, signal_row_df)

        predicted_in_minutes = 30 if best_prob >= RISK_THRESHOLDS["HIGH"] else 60

        return {
            "fault_category": best_fault,
            "probability": round(best_prob, 4),
            "confidence": _confidence_label(best_prob),
            "risk_level": _risk_level(best_prob),
            "shap_top_features": shap_features,
            "predicted_in_minutes": predicted_in_minutes,
            "all_fault_probabilities": {
                k: round(v, 4) for k, v in fault_proba.items()
            },
        }

    # ------------------------------------------------------------------
    # Batch prediction
    # ------------------------------------------------------------------
    def predict_batch(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Score an entire DataFrame.

        Adds columns
        ------------
        pred_fault_category, pred_probability, pred_confidence, pred_risk_level
        """
        self._assert_loaded()

        X = self._align_features(df)
        proba_matrix = self.model.predict_proba(X)  # (n_rows, n_seen_classes)

        # model.classes_ only contains labels seen during training —
        # may be fewer than FAULT_LABELS if some categories were absent.
        # Decode numeric class indices back to string labels.
        seen_class_indices = self.model.classes_          # e.g. [0, 1, 3, 5]
        seen_class_labels = self.label_encoder.inverse_transform(seen_class_indices)

        # Build a full (n_rows × n_all_labels) DataFrame, defaulting to 0
        all_labels = list(self.label_encoder.classes_)   # always all 6
        results = pd.DataFrame(0.0, index=df.index, columns=all_labels)
        for col_idx, label in enumerate(seen_class_labels):
            results[label] = proba_matrix[:, col_idx]

        # Pick best non-normal fault per row
        fault_cols = [c for c in all_labels if c != "normal"]
        results["pred_fault_category"] = results[fault_cols].idxmax(axis=1)
        results["pred_probability"] = results[fault_cols].max(axis=1)
        results["pred_risk_level"] = results["pred_probability"].map(_risk_level)
        results["pred_confidence"] = results["pred_probability"].map(_confidence_label)

        out = df.copy()
        for col in ["pred_fault_category", "pred_probability", "pred_risk_level", "pred_confidence"]:
            out[col] = results[col].values

        return out

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _assert_loaded(self) -> None:
        if not self._is_loaded:
            raise RuntimeError("Model not loaded. Call load() or train() first.")

    def _align_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Ensure df has exactly self.feature_list columns (fill missing with 0)."""
        missing = [c for c in self.feature_list if c not in df.columns]
        if missing:
            logger.warning("Filling %d missing feature columns with 0.", len(missing))
        X = df.reindex(columns=self.feature_list, fill_value=0.0)
        return X.astype(float)

    def _top_shap_features(
        self,
        row_aligned: pd.DataFrame,
        fault_category: str,
        original_row: pd.DataFrame,
        top_n: int = 5,
    ) -> list[dict[str, Any]]:
        """Return top-N SHAP feature impacts for the predicted fault class."""
        try:
            shap_vals = self.shap_explainer.shap_values(row_aligned)

            # shap_vals is list[n_seen_classes] — index into it using the
            # model's own classes_ (not the full label_encoder.classes_)
            seen_labels = list(self.label_encoder.inverse_transform(self.model.classes_))
            if fault_category not in seen_labels:
                # Fall back to highest-impact class available
                class_pos = 0
            else:
                class_pos = seen_labels.index(fault_category)

            # Handle both list-of-arrays and single 3D array formats
            if isinstance(shap_vals, list):
                vals = shap_vals[class_pos][0]
            else:
                # shap_vals shape: (n_rows, n_features, n_classes)
                vals = shap_vals[0, :, class_pos]

            top_idx = np.argsort(np.abs(vals))[::-1][:top_n]
            result = []
            for idx in top_idx:
                feat_name = self.feature_list[idx]
                raw_val = (
                    float(original_row[feat_name].iloc[0])
                    if feat_name in original_row.columns
                    else 0.0
                )
                result.append(
                    {
                        "sensor": feat_name,
                        "impact": round(float(vals[idx]), 4),
                        "current_value": round(raw_val, 4),
                    }
                )
            return result
        except Exception as exc:
            logger.warning("SHAP computation failed: %s", exc)
            return []