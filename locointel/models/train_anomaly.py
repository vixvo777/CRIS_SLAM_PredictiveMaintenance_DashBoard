#!/usr/bin/env python3
"""
LocoIntel — train_anomaly.py
Offline training script for the LSTM Autoencoder anomaly detector.

v2 changes
----------
- Loads from SIGNAL_PARQUET_DIR (partitioned Parquet) instead of
  features.parquet or a single CSV.
- Only loads MOVING rows with label == "normal" for training
  (stationary rows are constant anomaly noise — excluded).
- Scoring writes per-locoid to anomaly_scores.parquet incrementally
  so RAM stays bounded (one locoid at a time).
- GPU batch size default 128 (tuned for RTX 3050 6GB + WINDOW_SIZE=30).
- Mixed precision handled inside anomaly_detector.train().

Usage
-----
    python train_anomaly.py
    python train_anomaly.py --epochs 50 --batch-size 64
    python train_anomaly.py --score          # score after training
    python train_anomaly.py --loco 31604     # single loco debug
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import logging
import pandas as pd
import numpy as np
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("train_anomaly")

try:
    from config.settings import SIGNAL_PARQUET_DIR, OUTPUT_DIR
except ImportError:
    _ROOT              = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    OUTPUT_DIR         = os.path.join(_ROOT, "output")
    SIGNAL_PARQUET_DIR = os.path.join(OUTPUT_DIR, "signal_partitions")

from models.anomaly_detector import train, score_dataframe, load_model, SCORES_PATH
from models.operational_config import add_operational_context


# ── Parquet helpers ───────────────────────────────────────────

def _list_loco_dirs(parquet_dir: Path) -> list[Path]:
    """Return sorted list of locoid= partition directories."""
    if not parquet_dir.exists():
        raise FileNotFoundError(f"SIGNAL_PARQUET_DIR not found: {parquet_dir}")
    dirs = sorted([
        p for p in parquet_dir.iterdir()
        if p.is_dir() and p.name.startswith("locoid=")
    ])
    if not dirs:
        raise FileNotFoundError(
            f"No locoid= partitions found in {parquet_dir}. "
            "Run the ETL pipeline first."
        )
    return dirs


def _load_normal_moving(loco_dir: Path) -> pd.DataFrame:
    """
    Load one loco's data and return only normal + moving rows.
    These are the only rows the autoencoder should learn from.
    """
    df = pd.read_parquet(loco_dir)
    df["devicetime"] = pd.to_datetime(df["devicetime"], errors="coerce")

    # Filter to normal label if available
    if "label" in df.columns:
        df = df[df["label"] == "normal"].copy()

    # Filter to moving rows via operational context
    ctx = add_operational_context(df)
    df  = ctx[ctx["_moving"] & ~ctx["_suppress_all"]].copy()

    return df.reset_index(drop=True)


# ── Main ──────────────────────────────────────────────────────

def main(args):
    parquet_dir = Path(SIGNAL_PARQUET_DIR)

    # ── Single-loco debug mode ────────────────────────────────
    if args.loco:
        loco_dir = parquet_dir / f"locoid={args.loco}"
        if not loco_dir.exists():
            logger.error(f"No partition found for loco {args.loco}")
            sys.exit(1)
        loco_dirs = [loco_dir]
        logger.info(f"Single-loco mode: {args.loco}")
    else:
        loco_dirs = _list_loco_dirs(parquet_dir)
        logger.info(f"Found {len(loco_dirs)} loco partitions")

    # ── Load normal+moving rows from all locos ────────────────
    frames = []
    for loco_dir in loco_dirs:
        locoid = loco_dir.name.replace("locoid=", "")
        try:
            df = _load_normal_moving(loco_dir)
            if len(df) < 50:
                logger.info(f"  Loco {locoid}: only {len(df)} normal+moving rows — skip")
                continue
            frames.append(df)
            logger.info(f"  Loco {locoid}: {len(df):,} normal+moving rows loaded")
        except Exception as e:
            logger.warning(f"  Loco {locoid}: load failed — {e}")

    if not frames:
        logger.error("No usable data found. Aborting.")
        sys.exit(1)

    normal_df = pd.concat(frames, ignore_index=True)
    logger.info(
        f"Training data: {len(normal_df):,} rows | "
        f"{normal_df['locoid'].nunique()} locos | "
        f"sensors from {len(normal_df.columns)} columns"
    )

    if len(normal_df) < 500:
        logger.error(
            f"Too few normal+moving rows ({len(normal_df)}) — need ≥500. "
            "Check that ETL pipeline has run with at least some data."
        )
        sys.exit(1)

    # ── Train ─────────────────────────────────────────────────
    logger.info(
        f"Training LSTM Autoencoder | "
        f"epochs={args.epochs} | batch={args.batch_size} | lr={args.lr}"
    )
    artifacts = train(
        normal_df,
        epochs     = args.epochs,
        batch_size = args.batch_size,
        lr         = args.lr,
        val_split  = 0.1,
    )
    logger.info("Training complete.")

    # ── Score full dataset per locoid (incremental, RAM-safe) ─
    if args.score:
        logger.info("Scoring all locos from partitioned Parquet …")
        scored_frames = []

        for loco_dir in loco_dirs:
            locoid = loco_dir.name.replace("locoid=", "")
            try:
                df = pd.read_parquet(loco_dir)
                df["devicetime"] = pd.to_datetime(df["devicetime"], errors="coerce")

                # Score only moving rows (stationary = constant noise)
                ctx    = add_operational_context(df)
                moving = ctx[ctx["_moving"]].copy()

                if moving.empty:
                    logger.info(f"  Loco {locoid}: all stationary — skip scoring")
                    continue

                scored = score_dataframe(moving, artifacts)
                scored_frames.append(scored)
                flag_rate = scored["anomaly_flag"].mean()
                logger.info(
                    f"  Loco {locoid}: {len(scored):,} rows scored | "
                    f"anomaly rate: {flag_rate:.1%}"
                )
            except Exception as e:
                logger.warning(f"  Loco {locoid}: scoring failed — {e}")

        if scored_frames:
            combined = pd.concat(scored_frames, ignore_index=True)
            out_path = Path(SCORES_PATH)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            combined.to_parquet(out_path, index=False)
            logger.info(
                f"Anomaly scores saved → {out_path} "
                f"({len(combined):,} rows | "
                f"overall anomaly rate: {combined['anomaly_flag'].mean():.1%})"
            )

            # Per-loco summary
            if "locoid" in combined.columns:
                loco_rates = combined.groupby("locoid")["anomaly_flag"].mean()
                logger.info("Per-loco anomaly rates:")
                for loco, rate in loco_rates.items():
                    logger.info(f"  Loco {loco}: {rate:.1%}")
        else:
            logger.warning("No locos were scored successfully.")

    logger.info("Done. Model saved to output/anomaly_model/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="LocoIntel Anomaly Detection — Training Script"
    )
    parser.add_argument(
        "--epochs", type=int, default=30,
        help="Training epochs (default: 30)",
    )
    parser.add_argument(
        "--batch-size", type=int, default=128,
        help="Batch size (default: 128 for RTX 3050 6GB). Reduce to 64 if OOM.",
    )
    parser.add_argument(
        "--lr", type=float, default=1e-3,
        help="Learning rate (default: 0.001)",
    )
    parser.add_argument(
        "--score", action="store_true",
        help="Score all locos after training and save anomaly_scores.parquet",
    )
    parser.add_argument(
        "--loco", type=str, default=None,
        help="Debug: train + score on a single locoid only",
    )
    args = parser.parse_args()
    main(args)