"""
LocoIntel — run_pipeline.py
Run this from the project root:
    python run_pipeline.py --signal-csv data/signal.csv --fault-csv data/fault.csv

This fixes the ModuleNotFoundError by setting the correct Python path.
"""

import sys
import os

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

import argparse
from locointel.etl.pipeline import run_pipeline

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LocoIntel Phase 1 ETL Pipeline")
    parser.add_argument("--signal-csv",    type=str, required=True,  help="Path to signal CSV")
    parser.add_argument("--fault-csv",     type=str, required=True,  help="Path to fault CSV")
    parser.add_argument("--skip-features", action="store_true",       help="Skip feature engineering")
    parser.add_argument("--no-save",       action="store_true",       help="Don't save parquet files")
    args = parser.parse_args()

    result = run_pipeline(
        use_csv=True,
        signal_csv=args.signal_csv,
        fault_csv=args.fault_csv,
        save_outputs=not args.no_save,
        skip_features=args.skip_features,
    )

    print("\n✅ Pipeline completed successfully")
    print(f"   Signal rows  : {len(result['clean_signal']):,}")
    print(f"   Fault records: {len(result['clean_fault']):,}")
    print(f"   Match rate   : {result['quality_report']['match_rate_pct']}%")
    print(f"   Labels       : {result['quality_report']['label_distribution']}")
