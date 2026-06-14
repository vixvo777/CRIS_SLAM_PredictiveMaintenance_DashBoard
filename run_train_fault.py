"""
LocoIntel — Root-Level Fault Predictor Training Runner
========================================================
Mirrors the pattern of run_train_anomaly.py.

Usage
-----
    python run_train_fault.py

Steps performed
---------------
1.  Adds project root to sys.path.
2.  Loads output/features.parquet.
3.  Optionally reloads the latest sensor data from the database / raw files
    (extend _load_latest_signals() below as needed).
4.  Trains FaultPredictor (LightGBM multi-class + one-vs-rest + SHAP).
5.  Scores the full feature set and prints a summary.
6.  Saves artefacts to output/fault_model/.
"""

import sys
import os

_ROOT = os.path.dirname(os.path.abspath(__file__))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import logging
from pathlib import Path

import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("run_train_fault")

# ---------------------------------------------------------------------------
# Settings / paths
# ---------------------------------------------------------------------------
try:
    from locointel.config.settings import FEATURES_PATH
except ImportError:
    FEATURES_PATH = os.path.join(_ROOT, "output", "features.parquet")

OUTPUT_DIR =  "output"
FAULT_MODEL_DIR = "output/fault_model"


# ---------------------------------------------------------------------------
# Optional: load latest raw signals (extend as needed)
# ---------------------------------------------------------------------------
def _load_latest_signals() -> pd.DataFrame | None:
    """
    Hook for loading the most recent sensor data before training.
    Return None to use the pre-built features.parquet only.
    """
    # Example — uncomment and adapt:
    # from data.loader import load_signals
    # return load_signals(days=90)
    return None


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    from locointel.models.train_fault_predictor import main as train_main

    features_path = Path(FEATURES_PATH)
    if not features_path.exists():
        logger.error(
            "Features file not found: %s\n"
            "Run the feature engineering pipeline before training.",
            features_path,
        )
        sys.exit(1)

    logger.info("=" * 60)
    logger.info("LocoIntel — Fault Predictor Training")
    logger.info("=" * 60)
    logger.info("Features : %s", features_path)
    logger.info("Output   : %s", FAULT_MODEL_DIR)

    # Optional signal refresh
    fresh = _load_latest_signals()
    if fresh is not None and not fresh.empty:
        logger.info(
            "Fresh signal data loaded: %d rows — merging with features …", len(fresh)
        )
        # Merge or replace features here as needed for your pipeline.
        # For now, we log and proceed with features.parquet.

    # Delegate to models/train_fault_predictor.py
    train_main()

    # ---- Post-training: score full dataset & print fleet summary ----
    logger.info("Scoring full feature set for fleet summary …")
    try:
        from locointel.models.fault_predictor import FaultPredictor

        df = pd.read_parquet(features_path)
        predictor = FaultPredictor()
        predictor.load()

        scored = predictor.predict_batch(df.head(5000))  # cap for speed

        summary = (
            scored.groupby("pred_risk_level")["pred_probability"]
            .agg(["count", "mean", "max"])
            .rename(columns={"count": "rows", "mean": "avg_prob", "max": "max_prob"})
        )
        print("\n" + "=" * 60)
        print("Fleet Risk Distribution (sample of 5 000 rows)")
        print("=" * 60)
        print(summary.to_string())
        print()

        fault_summary = scored["pred_fault_category"].value_counts()
        print("Predicted Fault Category Distribution")
        print("-" * 40)
        print(fault_summary.to_string())
        print()

    except Exception as exc:
        logger.warning("Post-training scoring failed (non-fatal): %s", exc)

    logger.info("run_train_fault.py complete.")


if __name__ == "__main__":
    main()
