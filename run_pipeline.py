"""
LocoIntel — run_pipeline.py
Run this from the project root:

    # New (folder-based, recommended):
    python run_pipeline.py --signal-dir data/signals/ --fault-dir data/faults/

    # Legacy (single-file):
    python run_pipeline.py --signal-csv data/signal.csv --fault-csv data/fault.csv
"""

import sys
import os

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

import argparse
from locointel.etl.pipeline import run_pipeline

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LocoIntel Streaming ETL Pipeline")

    # New folder-based args
    parser.add_argument("--signal-dir",    type=str, default=None, help="Folder of signal CSVs")
    parser.add_argument("--fault-dir",     type=str, default=None, help="Folder of fault CSVs")

    # Legacy single-file args
    parser.add_argument("--signal-csv",    type=str, default=None, help="[Legacy] Path to single signal CSV")
    parser.add_argument("--fault-csv",     type=str, default=None, help="[Legacy] Path to single fault CSV")

    # Filters
    parser.add_argument("--loco-ids",      type=str, default=None, help="Comma-separated loco IDs e.g. 42397,30114")
    parser.add_argument("--start-date",    type=str, default=None, help="Start date YYYY-MM-DD")
    parser.add_argument("--end-date",      type=str, default=None, help="End date YYYY-MM-DD")

    # Flags
    parser.add_argument("--skip-features", action="store_true",    help="Skip feature engineering")
    parser.add_argument("--no-save",       action="store_true",    help="Don't save parquet files")

    args = parser.parse_args()

    # Validate: must provide at least one input source
    if not any([args.signal_dir, args.fault_dir, args.signal_csv, args.fault_csv]):
        parser.error("Provide --signal-dir/--fault-dir (recommended) or --signal-csv/--fault-csv (legacy)")

    loco_ids = [x.strip() for x in args.loco_ids.split(",")] if args.loco_ids else None

    result = run_pipeline(
        signal_dir    = args.signal_dir,
        fault_dir     = args.fault_dir,
        signal_csv    = args.signal_csv,
        fault_csv     = args.fault_csv,
        loco_ids      = loco_ids,
        start_date    = args.start_date,
        end_date      = args.end_date,
        save_outputs  = not args.no_save,
        skip_features = args.skip_features,
    )

    qr = result["quality_report"]
    print("\n✅ Pipeline completed successfully")
    print(f"   Files processed : {qr['files_processed']}")
    print(f"   Signal rows     : {qr['total_signal_rows']:,}")
    print(f"   Rows → Parquet  : {qr['rows_written_to_parquet']:,}")
    print(f"   Fault records   : {qr['total_fault_records']:,}")
    print(f"   Match rate      : {qr['match_rate_pct']}%")
    print(f"   Locos           : {len(qr['locos_with_data'])}")
    print(f"   Date range      : {qr['date_range']['start']} → {qr['date_range']['end']}")
    print(f"   Elapsed         : {qr['elapsed_sec']}s")
    print(f"   Labels          : {qr['label_distribution']}")