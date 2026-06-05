# ============================================================
#  LocoIntel — etl/pipeline.py
#  Master Phase 1 pipeline — runs all ETL steps in order:
#    1. Ingest from SSMS (or CSV)
#    2. Clean signals + faults
#    3. Merge fault ↔ signal
#    4. Label pre-fault windows
#    5. Engineer features
#    6. Save outputs as Parquet
# ============================================================

import os
import json
import logging
import pandas as pd
from datetime import datetime
from pathlib import Path

from etl.ingestion         import fetch_signal_data, fetch_fault_data, load_from_csv
from etl.cleaning          import clean_signal_data, clean_fault_data
from etl.fault_labeling    import merge_fault_signal, create_labeled_windows, generate_merge_quality_report
from etl.feature_engineering import engineer_features
from config.settings       import (
    OUTPUT_DIR,
    CLEAN_SIGNAL_PATH,
    CLEAN_FAULT_PATH,
    MERGED_PATH,
    FEATURES_PATH,
)

# ── Logging setup ────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("output/pipeline.log", mode="a"),
    ]
)
logger = logging.getLogger("pipeline")


def run_pipeline(
    use_csv:      bool        = False,
    signal_csv:   str         = None,
    fault_csv:    str         = None,
    loco_ids:     list        = None,
    start_date:   str         = None,
    end_date:     str         = None,
    save_outputs: bool        = True,
    skip_features: bool       = False,
) -> dict:
    """
    Run the full Phase 1 ETL pipeline.

    Args:
        use_csv:       If True, load from CSV files instead of SSMS
        signal_csv:    Path to signal CSV (required if use_csv=True)
        fault_csv:     Path to fault CSV (required if use_csv=True)
        loco_ids:      Filter to specific locomotive IDs
        start_date:    Filter start date "YYYY-MM-DD"
        end_date:      Filter end date "YYYY-MM-DD"
        save_outputs:  Save Parquet files to OUTPUT_DIR
        skip_features: Skip feature engineering (faster for debugging)

    Returns:
        dict with all output DataFrames and quality report
    """
    start_time = datetime.now()
    logger.info("=" * 60)
    logger.info("  LocoIntel Phase 1 Pipeline Starting")
    logger.info(f"  Mode: {'CSV' if use_csv else 'SSMS'}")
    logger.info("=" * 60)

    Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)

    # ── Step 1: Ingest ───────────────────────────────────────
    logger.info("\n[STEP 1] Data Ingestion")
    if use_csv:
        if not signal_csv or not fault_csv:
            raise ValueError("signal_csv and fault_csv paths required when use_csv=True")
        raw_signal, raw_fault = load_from_csv(signal_csv, fault_csv)
    else:
        raw_signal = fetch_signal_data(loco_ids=loco_ids, start_date=start_date, end_date=end_date)
        raw_fault  = fetch_fault_data(loco_ids=loco_ids, start_date=start_date, end_date=end_date)

    logger.info(f"  Raw signal: {len(raw_signal):,} rows | Raw fault: {len(raw_fault):,} rows")

    # ── Step 2: Clean ────────────────────────────────────────
    logger.info("\n[STEP 2] Data Cleaning")
    clean_signal = clean_signal_data(raw_signal)
    clean_fault  = clean_fault_data(raw_fault)

    if save_outputs:
        clean_signal.to_parquet(CLEAN_SIGNAL_PATH, index=False)
        clean_fault.to_parquet(CLEAN_FAULT_PATH, index=False)
        logger.info(f"  Saved: {CLEAN_SIGNAL_PATH}")
        logger.info(f"  Saved: {CLEAN_FAULT_PATH}")

    # ── Step 3: Merge fault ↔ signal ─────────────────────────
    logger.info("\n[STEP 3] Fault ↔ Signal Merge")
    merged = merge_fault_signal(clean_signal, clean_fault)

    # ── Step 4: Label pre-fault windows ─────────────────────
    logger.info("\n[STEP 4] Fault Window Labeling")
    labeled = create_labeled_windows(merged, clean_fault)

    if save_outputs:
        labeled.to_parquet(MERGED_PATH, index=False)
        logger.info(f"  Saved: {MERGED_PATH}")

    # ── Step 5: Quality report ───────────────────────────────
    logger.info("\n[STEP 5] Quality Report")
    quality_report = generate_merge_quality_report(merged, clean_fault, labeled)

    if save_outputs:
        report_path = f"{OUTPUT_DIR}/quality_report.json"
        with open(report_path, "w") as f:
            json.dump(quality_report, f, indent=2, default=str)
        logger.info(f"  Saved: {report_path}")

    # ── Step 6: Feature Engineering ──────────────────────────
    features_df = None
    if not skip_features:
        logger.info("\n[STEP 6] Feature Engineering")
        features_df = engineer_features(labeled)

        if save_outputs:
            features_df.to_parquet(FEATURES_PATH, index=False)
            logger.info(f"  Saved: {FEATURES_PATH}")
    else:
        logger.info("\n[STEP 6] Feature Engineering SKIPPED")

    # ── Done ─────────────────────────────────────────────────
    elapsed = (datetime.now() - start_time).total_seconds()
    logger.info("\n" + "=" * 60)
    logger.info(f"  Pipeline Complete in {elapsed:.1f}s")
    logger.info("=" * 60)

    return {
        "raw_signal":     raw_signal,
        "raw_fault":      raw_fault,
        "clean_signal":   clean_signal,
        "clean_fault":    clean_fault,
        "merged":         merged,
        "labeled":        labeled,
        "features":       features_df,
        "quality_report": quality_report,
        "elapsed_sec":    elapsed,
    }


def load_outputs() -> dict:
    """
    Load previously saved pipeline outputs from Parquet.
    Use this to skip re-running the pipeline.
    """
    logger.info("Loading saved pipeline outputs...")
    return {
        "clean_signal": pd.read_parquet(CLEAN_SIGNAL_PATH),
        "clean_fault":  pd.read_parquet(CLEAN_FAULT_PATH),
        "labeled":      pd.read_parquet(MERGED_PATH),
        "features":     pd.read_parquet(FEATURES_PATH),
    }


# ── CLI Entry Point ──────────────────────────────────────────
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="LocoIntel Phase 1 ETL Pipeline")
    parser.add_argument("--csv",         action="store_true", help="Use CSV files instead of SSMS")
    parser.add_argument("--signal-csv",  type=str, help="Path to signal CSV")
    parser.add_argument("--fault-csv",   type=str, help="Path to fault CSV")
    parser.add_argument("--loco-ids",    type=str, help="Comma-separated loco IDs e.g. 42397,30114")
    parser.add_argument("--start-date",  type=str, help="Start date YYYY-MM-DD")
    parser.add_argument("--end-date",    type=str, help="End date YYYY-MM-DD")
    parser.add_argument("--skip-features", action="store_true", help="Skip feature engineering")
    args = parser.parse_args()

    loco_ids = [x.strip() for x in args.loco_ids.split(",")] if args.loco_ids else None

    result = run_pipeline(
        use_csv=args.csv,
        signal_csv=args.signal_csv,
        fault_csv=args.fault_csv,
        loco_ids=loco_ids,
        start_date=args.start_date,
        end_date=args.end_date,
        skip_features=args.skip_features,
    )

    print("\n✅ Pipeline completed successfully")
    print(f"   Signal rows:  {len(result['clean_signal']):,}")
    print(f"   Fault records: {len(result['clean_fault']):,}")
    print(f"   Match rate:   {result['quality_report']['match_rate_pct']}%")
    print(f"   Labels:       {result['quality_report']['label_distribution']}")
