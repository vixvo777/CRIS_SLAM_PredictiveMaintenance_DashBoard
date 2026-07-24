"""
LocoIntel — run_train_anomaly.py
Run this from the project root AFTER running run_pipeline.py:
    python run_train_anomaly.py
    python run_train_anomaly.py --epochs 50
    python run_train_anomaly.py --signal-csv data/signal.csv --fault-csv data/fault.csv
"""

import sys
import os

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

import argparse
import logging
import pandas as pd
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("train_anomaly")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train LocoIntel Anomaly Detection Model")
    parser.add_argument("--signal-csv",  type=str,   default=None,  help="Signal CSV path (skips pipeline if given)")
    parser.add_argument("--fault-csv",   type=str,   default=None,  help="Fault CSV path")
    parser.add_argument("--epochs",      type=int,   default=30,    help="Training epochs (default: 30)")
    parser.add_argument("--batch-size",  type=int,   default=64,    help="Batch size (default: 64)")
    parser.add_argument("--lr",          type=float, default=1e-3,  help="Learning rate (default: 0.001)")
    args = parser.parse_args()

    from locointel.config.settings import FEATURES_PATH, CLEAN_SIGNAL_PATH
    from locointel.models.anomaly_detector import train, score_dataframe, load_model

    # ── Load data ─────────────────────────────────────────────
    if Path(FEATURES_PATH).exists():
        logger.info(f"Loading features from {FEATURES_PATH}")
        df = pd.read_parquet(FEATURES_PATH)
    elif Path(CLEAN_SIGNAL_PATH).exists():
        logger.info(f"features.parquet not found — using {CLEAN_SIGNAL_PATH}")
        df = pd.read_parquet(CLEAN_SIGNAL_PATH)
    elif args.signal_csv:
        logger.info(f"Loading from CSV: {args.signal_csv}")
        from locointel.etl.pipeline import run_pipeline
        result = run_pipeline(
            use_csv=True,
            signal_csv=args.signal_csv,
            fault_csv=args.fault_csv,
        )
        df = result["features"] or result["labeled"]
    else:
        logger.error(
            "No data found. Either:\n"
            "  1. Run run_pipeline.py first, OR\n"
            "  2. Pass --signal-csv and --fault-csv"
        )
        sys.exit(1)

    df["devicetime"] = pd.to_datetime(df["devicetime"], errors="coerce")
    logger.info(f"Loaded {len(df):,} rows")

    # ── Filter normal rows ────────────────────────────────────
    if "label" in df.columns:
        normal_df = df[df["label"] == "normal"].copy()
        logger.info(f"Normal rows: {len(normal_df):,} / {len(df):,} ({len(normal_df)/len(df):.1%})")
    else:
        logger.warning("No 'label' column — training on all data")
        normal_df = df.copy()

    if len(normal_df) < 500:
        logger.error(f"Too few normal rows ({len(normal_df)}) — need at least 500")
        sys.exit(1)

    # ── Train ─────────────────────────────────────────────────
    artifacts = train(
        normal_df,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
    )
    logger.info("Training complete.")

    # ── Score and save ────────────────────────────────────────
    logger.info("Scoring full dataset...")
    scored = score_dataframe(df, artifacts)
    out_path = "output/anomaly_scores.parquet"
    Path("output").mkdir(exist_ok=True)
    scored.to_parquet(out_path, index=False)
    logger.info(f"Saved: {out_path}")
    logger.info(f"Anomaly rate: {scored['anomaly_flag'].mean():.2%}")

    print("\n✅ Anomaly model trained successfully")
    print(f"   Model saved : output/anomaly_model/")
    print(f"   Scores saved: {out_path}")
    print(f"   Anomaly rate: {scored['anomaly_flag'].mean():.2%}")
