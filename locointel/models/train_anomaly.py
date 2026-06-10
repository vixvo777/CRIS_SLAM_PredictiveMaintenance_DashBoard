#!/usr/bin/env python3
# ============================================================
#  LocoIntel — models/train_anomaly.py
#  Offline training script for LSTM Autoencoder.
#
#  Run AFTER Phase 1 pipeline has produced features.parquet
#  Usage:
#    python models/train_anomaly.py
#    python models/train_anomaly.py --epochs 50 --csv
# ============================================================

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import logging
import pandas as pd
import numpy as np
from pathlib import Path

from models.anomaly_detector import train, score_dataframe, load_model
from config.settings import FEATURES_PATH, CLEAN_SIGNAL_PATH

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("train_anomaly")


def main(args):
    # ── Load data ────────────────────────────────────────────
    path = args.input or FEATURES_PATH
    if not Path(path).exists():
        # Fall back to clean signals
        path = CLEAN_SIGNAL_PATH
        logger.warning(f"features.parquet not found — using {path}")

    logger.info(f"Loading data from: {path}")
    if path.endswith(".csv"):
        df = pd.read_csv(path, low_memory=False)
    else:
        df = pd.read_parquet(path)

    df["devicetime"] = pd.to_datetime(df["devicetime"], errors="coerce")
    logger.info(f"Loaded {len(df):,} rows × {len(df.columns)} cols")

    # ── Filter to normal rows only ───────────────────────────
    if "label" in df.columns:
        normal_df = df[df["label"] == "normal"].copy()
        logger.info(f"Normal rows: {len(normal_df):,} / {len(df):,} ({len(normal_df)/len(df):.1%})")
    else:
        # No labels yet — use all data (unsupervised baseline)
        logger.warning("No 'label' column found — training on all data (unsupervised)")
        normal_df = df.copy()

    if len(normal_df) < 500:
        logger.error(f"Too few normal rows ({len(normal_df)}) — need at least 500. Aborting.")
        sys.exit(1)

    # ── Train ────────────────────────────────────────────────
    logger.info(f"Training LSTM Autoencoder | epochs={args.epochs} | batch={args.batch_size}")
    artifacts = train(
        normal_df,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        val_split=0.1,
    )
    logger.info("Training complete.")

    # ── Score full dataset and save ──────────────────────────
    if args.score:
        logger.info("Scoring full dataset...")
        scored = score_dataframe(df, artifacts)

        out_path = "output/anomaly_scores.parquet"
        scored.to_parquet(out_path, index=False)
        logger.info(f"Anomaly scores saved to: {out_path}")

        # Print summary
        flag_rate = scored["anomaly_flag"].mean()
        logger.info(f"Overall anomaly rate: {flag_rate:.2%}")

        if "locoid" in scored.columns:
            loco_rates = scored.groupby("locoid")["anomaly_flag"].mean()
            logger.info("Per-loco anomaly rates:")
            for loco, rate in loco_rates.items():
                logger.info(f"  Loco {loco}: {rate:.2%}")

    logger.info("Done. Model saved to output/anomaly_model/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train LocoIntel Anomaly Detection Model")
    parser.add_argument("--input",      type=str,   default=None,  help="Input parquet/CSV path")
    parser.add_argument("--epochs",     type=int,   default=30,    help="Training epochs (default: 30)")
    parser.add_argument("--batch-size", type=int,   default=64,    help="Batch size (default: 64)")
    parser.add_argument("--lr",         type=float, default=1e-3,  help="Learning rate (default: 0.001)")
    parser.add_argument("--score",      action="store_true",        help="Score full dataset after training")
    parser.add_argument("--csv",        action="store_true",        help="Load from CSV instead of parquet")
    args = parser.parse_args()

    if args.csv:
        args.input = "/mnt/user-data/uploads/Loco_process_signals_25092025_05102025.csv"

    main(args)
