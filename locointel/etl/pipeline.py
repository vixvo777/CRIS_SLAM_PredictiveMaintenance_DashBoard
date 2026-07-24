# ============================================================
#  LocoIntel — etl/pipeline.py
#  Streaming Phase 1 pipeline — processes 250GB without
#  loading everything into RAM.
#
#  Checkpoint/resume: saves progress after each file so the
#  pipeline can be killed and restarted without reprocessing.
# ============================================================

import os
import sys
import json
import logging
import pickle
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from datetime import datetime
from pathlib import Path
from typing import Optional

from locointel.etl.ingestion import (
    scan_signal_files,
    scan_fault_files,
    load_signal_file,
    load_fault_files,
    filter_faults_for_window,
    update_boundary_state,
    strip_boundary_rows,
)
from locointel.etl.cleaning import clean_signal_data, clean_fault_data
from locointel.etl.fault_labeling import (
    merge_fault_signal,
    create_labeled_windows,
    generate_merge_quality_report,
)
from locointel.etl.feature_engineering import engineer_features
from locointel.config.settings import (
    OUTPUT_DIR,
    SIGNAL_DATA_DIR,
    FAULT_DATA_DIR,
    SIGNAL_PARQUET_DIR,
    CLEAN_FAULT_PATH,
    QUALITY_REPORT_PATH,
    SIGNAL_TIME_COL,
    PRE_FAULT_WINDOW_MIN,
    POST_FAULT_WINDOW_MIN,
)

# ── Logging setup ─────────────────────────────────────────────
Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)

_console_handler = logging.StreamHandler(
    stream=open(sys.stdout.fileno(), mode='w', encoding='utf-8', closefd=False)
)
_file_handler = logging.FileHandler(
    str(Path(OUTPUT_DIR) / "pipeline.log"), mode="a", encoding="utf-8"
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[_console_handler, _file_handler],
)
logger = logging.getLogger("pipeline")

# ── Checkpoint paths ──────────────────────────────────────────
_CHECKPOINT_DIR          = Path(OUTPUT_DIR) / "checkpoints"
_CHECKPOINT_STATE_PATH   = _CHECKPOINT_DIR / "pipeline_state.pkl"
_CHECKPOINT_QUALITY_PATH = _CHECKPOINT_DIR / "quality_accumulator.pkl"
_CHECKPOINT_DONE_PATH    = _CHECKPOINT_DIR / "completed_files.json"


# ════════════════════════════════════════════════════════════
#  CHECKPOINT HELPERS
# ════════════════════════════════════════════════════════════

def _save_checkpoint(completed_files, boundary_state, quality):
    """Save pipeline progress so it can be resumed after a restart."""
    _CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    with open(_CHECKPOINT_DONE_PATH, "w") as f:
        json.dump(completed_files, f, indent=2)

    with open(_CHECKPOINT_STATE_PATH, "wb") as f:
        pickle.dump(boundary_state, f)

    with open(_CHECKPOINT_QUALITY_PATH, "wb") as f:
        pickle.dump(quality, f)

    logger.info(f"  Checkpoint saved | {len(completed_files)} file(s) done")


def _load_checkpoint():
    """
    Load saved checkpoint if it exists.
    Returns (completed_files, boundary_state, quality) or ([], {}, None).
    """
    if not _CHECKPOINT_DONE_PATH.exists():
        return [], {}, None

    try:
        with open(_CHECKPOINT_DONE_PATH, "r") as f:
            completed_files = json.load(f)

        with open(_CHECKPOINT_STATE_PATH, "rb") as f:
            boundary_state = pickle.load(f)

        with open(_CHECKPOINT_QUALITY_PATH, "rb") as f:
            quality = pickle.load(f)

        logger.info(f"  Checkpoint found | resuming after {len(completed_files)} completed file(s):")
        for stem in completed_files:
            logger.info(f"    [DONE] {stem}")

        return completed_files, boundary_state, quality

    except Exception as e:
        logger.warning(f"  Checkpoint load failed ({e}) -- starting fresh")
        return [], {}, None


def _clear_checkpoint():
    """Remove checkpoint files after a successful full run."""
    for p in [_CHECKPOINT_DONE_PATH, _CHECKPOINT_STATE_PATH, _CHECKPOINT_QUALITY_PATH]:
        if p.exists():
            p.unlink()
    logger.info("  Checkpoint cleared (pipeline completed successfully)")


# ════════════════════════════════════════════════════════════
#  PARQUET WRITER
# ════════════════════════════════════════════════════════════

def _write_parquet_partition(df: pd.DataFrame, output_dir: str) -> int:
    if df.empty:
        return 0

    df = df.copy()
    df["month"]  = df[SIGNAL_TIME_COL].dt.to_period("M").astype(str)
    df["locoid"] = df["locoid"].astype(str)

    table = pa.Table.from_pandas(df, preserve_index=False)

    pq.write_to_dataset(
        table,
        root_path=output_dir,
        partition_cols=["locoid", "month"],
        existing_data_behavior="overwrite_or_ignore",
        use_legacy_dataset=False,
    )

    return len(df)


# ════════════════════════════════════════════════════════════
#  QUALITY REPORT ACCUMULATOR
# ════════════════════════════════════════════════════════════

class _QualityAccumulator:
    def __init__(self):
        self.total_signal_rows   = 0
        self.total_fault_records = 0
        self.matched_faults      = 0
        self.label_counts        = {}
        self.locos_seen          = set()
        self.min_time            = None
        self.max_time            = None
        self.files_processed     = 0
        self.rows_written        = 0

    def update(self, labeled_df: pd.DataFrame, fault_df: pd.DataFrame):
        self.total_signal_rows   += len(labeled_df)
        self.total_fault_records += len(fault_df)
        self.matched_faults      += int(
            labeled_df.get("matched_fault_id", pd.Series(dtype=object)).notna().sum()
        )

        for label, count in labeled_df["label"].value_counts().items():
            self.label_counts[label] = self.label_counts.get(label, 0) + int(count)

        self.locos_seen.update(labeled_df["locoid"].astype(str).unique())

        chunk_min = labeled_df[SIGNAL_TIME_COL].min()
        chunk_max = labeled_df[SIGNAL_TIME_COL].max()
        if self.min_time is None or chunk_min < self.min_time:
            self.min_time = chunk_min
        if self.max_time is None or chunk_max > self.max_time:
            self.max_time = chunk_max

    def finish_file(self):
        self.files_processed += 1

    def to_dict(self, elapsed_sec: float) -> dict:
        total = max(1, self.total_fault_records)
        return {
            "files_processed":         self.files_processed,
            "total_signal_rows":       self.total_signal_rows,
            "total_fault_records":     self.total_fault_records,
            "matched_faults":          self.matched_faults,
            "unmatched_faults":        self.total_fault_records - self.matched_faults,
            "match_rate_pct":          round(self.matched_faults / total * 100, 2),
            "label_distribution":      self.label_counts,
            "locos_with_data":         sorted(self.locos_seen),
            "date_range": {
                "start": str(self.min_time),
                "end":   str(self.max_time),
            },
            "rows_written_to_parquet": self.rows_written,
            "elapsed_sec":             round(elapsed_sec, 1),
        }


# ════════════════════════════════════════════════════════════
#  MAIN PIPELINE
# ════════════════════════════════════════════════════════════

def run_pipeline(
    use_csv:       bool  = True,
    signal_csv:    str   = None,
    fault_csv:     str   = None,
    signal_dir:    str   = None,
    fault_dir:     str   = None,
    loco_ids:      list  = None,
    start_date:    str   = None,
    end_date:      str   = None,
    save_outputs:  bool  = True,
    skip_features: bool  = False,
    resume:        bool  = True,
) -> dict:
    """
    Run the full streaming ETL pipeline.
    Progress is checkpointed after each file.
    Restart with resume=True (default) to skip already-completed files.
    Pass --no-resume on the CLI to force a full restart.
    """
    start_time = datetime.now()
    logger.info("=" * 60)
    logger.info("  LocoIntel Streaming ETL Pipeline Starting")
    logger.info("=" * 60)

    Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)
    Path(SIGNAL_PARQUET_DIR).mkdir(parents=True, exist_ok=True)

    _signal_dir = signal_dir or SIGNAL_DATA_DIR
    _fault_dir  = fault_dir  or FAULT_DATA_DIR

    # ── Step 1: Scan files ────────────────────────────────────
    logger.info("\n[STEP 1] Scanning files")

    if signal_csv and not signal_dir:
        from datetime import date as _date
        signal_file_list = [(_date(2025, 1, 1), Path(signal_csv))]
        logger.info(f"  Legacy mode: single signal file -> {signal_csv}")
    else:
        signal_file_list = scan_signal_files(_signal_dir)

    if not signal_file_list:
        raise FileNotFoundError(f"No signal files found in {_signal_dir}")

    # ── Step 2: Load + clean ALL fault data upfront ───────────
    logger.info("\n[STEP 2] Loading all fault data")

    if fault_csv and not fault_dir:
        raw_fault = pd.read_csv(fault_csv)
        logger.info(f"  Legacy mode: single fault file -> {fault_csv}")
    else:
        raw_fault = load_fault_files(_fault_dir)

    clean_fault = clean_fault_data(raw_fault)

    if loco_ids:
        clean_fault = clean_fault[
            clean_fault["locoid"].astype(str).isin([str(x) for x in loco_ids])
        ].reset_index(drop=True)
        logger.info(f"  Fault filter -> {len(clean_fault):,} rows for locos {loco_ids}")

    if save_outputs:
        clean_fault.to_parquet(CLEAN_FAULT_PATH, index=False)
        logger.info(f"  Saved: {CLEAN_FAULT_PATH}")

    # ── Step 3: Stream signal files chunk-by-chunk ────────────
    logger.info(f"\n[STEP 3] Processing {len(signal_file_list)} signal file(s)")

    # ── Load checkpoint or start fresh ────────────────────────
    if resume:
        completed_files, boundary_state, saved_quality = _load_checkpoint()
    else:
        logger.info("  --no-resume: starting from scratch")
        completed_files, boundary_state, saved_quality = [], {}, None

    quality = saved_quality if saved_quality is not None else _QualityAccumulator()

    date_lo = pd.Timestamp(start_date) if start_date else None
    date_hi = pd.Timestamp(end_date)   if end_date   else None

    for file_idx, (file_date, signal_path) in enumerate(signal_file_list, 1):

        # ── Skip already-completed files ──────────────────────
        if signal_path.stem in completed_files:
            logger.info(
                f"\n-- File {file_idx}/{len(signal_file_list)}: "
                f"{signal_path.name}  [SKIPPED -- already done]"
            )
            continue

        logger.info(
            f"\n-- File {file_idx}/{len(signal_file_list)}: "
            f"{signal_path.name}  [{file_date}]"
        )

        chunk_iter, (min_time, max_time) = load_signal_file(signal_path, boundary_state)

        if date_lo and max_time and pd.Timestamp(max_time) < date_lo:
            logger.info(f"  Skipping: file ends {max_time} before start_date {start_date}")
            completed_files.append(signal_path.stem)
            _save_checkpoint(completed_files, boundary_state, quality)
            continue
        if date_hi and min_time and pd.Timestamp(min_time) > date_hi:
            logger.info(f"  Skipping: file starts {min_time} after end_date {end_date}")
            completed_files.append(signal_path.stem)
            _save_checkpoint(completed_files, boundary_state, quality)
            continue

        file_had_data   = False
        file_rows_total = 0

        for chunk_idx, raw_chunk in enumerate(chunk_iter):
            if raw_chunk.empty:
                continue

            clean_chunk = clean_signal_data(raw_chunk)
            if clean_chunk.empty:
                continue

            if loco_ids:
                clean_chunk = clean_chunk[
                    clean_chunk["locoid"].astype(str).isin([str(x) for x in loco_ids])
                ].reset_index(drop=True)
                if clean_chunk.empty:
                    continue

            if not skip_features:
                featured_chunk = engineer_features(clean_chunk, boundary_state)
            else:
                featured_chunk = clean_chunk

            real_chunk = strip_boundary_rows(featured_chunk)

            if real_chunk.empty:
                stripped_clean = strip_boundary_rows(clean_chunk)
                if not stripped_clean.empty:
                    boundary_state = update_boundary_state(stripped_clean, boundary_state)
                continue

            chunk_min = real_chunk[SIGNAL_TIME_COL].min()
            chunk_max = real_chunk[SIGNAL_TIME_COL].max()

            chunk_faults = filter_faults_for_window(
                clean_fault, chunk_min, chunk_max,
                pre_window_min=PRE_FAULT_WINDOW_MIN,
                post_window_min=POST_FAULT_WINDOW_MIN,
            )

            merged_chunk  = merge_fault_signal(real_chunk, chunk_faults)
            labeled_chunk = create_labeled_windows(merged_chunk, chunk_faults)

            if save_outputs:
                n_written = _write_parquet_partition(labeled_chunk, SIGNAL_PARQUET_DIR)
                quality.rows_written += n_written

            quality.update(labeled_chunk, chunk_faults)
            boundary_state = update_boundary_state(real_chunk, boundary_state)

            file_had_data    = True
            file_rows_total += len(real_chunk)

            if chunk_idx % 10 == 0:
                logger.info(
                    f"  ...chunk {chunk_idx} | "
                    f"file rows so far: {file_rows_total:,} | "
                    f"total written: {quality.rows_written:,}"
                )

        # ── File complete: checkpoint ─────────────────────────
        if file_had_data:
            quality.finish_file()
            logger.info(f"  File done | rows: {file_rows_total:,} | total written: {quality.rows_written:,}")
        else:
            logger.warning(f"  No valid rows produced from {signal_path.name}")

        completed_files.append(signal_path.stem)
        _save_checkpoint(completed_files, boundary_state, quality)

    # ── Step 4: Quality report ────────────────────────────────
    logger.info("\n[STEP 4] Quality Report")
    elapsed        = (datetime.now() - start_time).total_seconds()
    quality_report = quality.to_dict(elapsed)

    if save_outputs:
        with open(QUALITY_REPORT_PATH, "w") as f:
            json.dump(quality_report, f, indent=2, default=str)
        logger.info(f"  Saved: {QUALITY_REPORT_PATH}")

    logger.info("\n" + "=" * 60)
    logger.info(f"  Pipeline Complete in {elapsed:.1f}s")
    logger.info(f"  Files processed : {quality_report['files_processed']}")
    logger.info(f"  Signal rows     : {quality_report['total_signal_rows']:,}")
    logger.info(f"  Rows -> Parquet : {quality_report['rows_written_to_parquet']:,}")
    logger.info(f"  Fault match rate: {quality_report['match_rate_pct']}%")
    logger.info(f"  Locos           : {len(quality_report['locos_with_data'])}")
    logger.info("=" * 60)

    _clear_checkpoint()

    return {
        "raw_signal":     None,
        "raw_fault":      raw_fault,
        "clean_signal":   None,
        "clean_fault":    clean_fault,
        "merged":         None,
        "labeled":        None,
        "features":       None,
        "quality_report": quality_report,
        "elapsed_sec":    elapsed,
    }


# ════════════════════════════════════════════════════════════
#  LOAD OUTPUTS
# ════════════════════════════════════════════════════════════

def load_outputs(loco_ids=None, start_date=None, end_date=None):
    logger.info("Loading saved pipeline outputs from Parquet...")

    filters = []
    if loco_ids:
        filters.append(("locoid", "in", [str(x) for x in loco_ids]))
    if start_date:
        filters.append(("month", ">=", start_date[:7]))
    if end_date:
        filters.append(("month", "<=", end_date[:7]))

    features = pd.read_parquet(SIGNAL_PARQUET_DIR, filters=filters if filters else None)

    if start_date:
        features = features[features[SIGNAL_TIME_COL] >= pd.Timestamp(start_date)]
    if end_date:
        features = features[features[SIGNAL_TIME_COL] <= pd.Timestamp(end_date)]

    clean_fault = pd.read_parquet(CLEAN_FAULT_PATH)

    logger.info(f"  Loaded signal rows : {len(features):,}")
    logger.info(f"  Loaded fault rows  : {len(clean_fault):,}")

    return {
        "clean_signal": features,
        "clean_fault":  clean_fault,
        "labeled":      features,
        "features":     features,
    }


# ════════════════════════════════════════════════════════════
#  CLI ENTRY POINT
# ════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="LocoIntel Streaming ETL Pipeline")
    parser.add_argument("--signal-dir",    type=str, default=None)
    parser.add_argument("--fault-dir",     type=str, default=None)
    parser.add_argument("--signal-csv",    type=str, default=None)
    parser.add_argument("--fault-csv",     type=str, default=None)
    parser.add_argument("--loco-ids",      type=str, default=None)
    parser.add_argument("--start-date",    type=str, default=None)
    parser.add_argument("--end-date",      type=str, default=None)
    parser.add_argument("--skip-features", action="store_true")
    parser.add_argument("--no-resume",     action="store_true",
                        help="Ignore checkpoint and reprocess all files from scratch")

    args     = parser.parse_args()
    loco_ids = [x.strip() for x in args.loco_ids.split(",")] if args.loco_ids else None

    result = run_pipeline(
        signal_dir    = args.signal_dir,
        fault_dir     = args.fault_dir,
        signal_csv    = args.signal_csv,
        fault_csv     = args.fault_csv,
        loco_ids      = loco_ids,
        start_date    = args.start_date,
        end_date      = args.end_date,
        skip_features = args.skip_features,
        resume        = not args.no_resume,
    )

    qr = result["quality_report"]
    print("\n Pipeline completed successfully")
    print(f"   Files processed : {qr['files_processed']}")
    print(f"   Signal rows     : {qr['total_signal_rows']:,}")
    print(f"   Rows -> Parquet : {qr['rows_written_to_parquet']:,}")
    print(f"   Fault records   : {qr['total_fault_records']:,}")
    print(f"   Match rate      : {qr['match_rate_pct']}%")
    print(f"   Locos           : {len(qr['locos_with_data'])}")
    print(f"   Date range      : {qr['date_range']['start']} -> {qr['date_range']['end']}")
    print(f"   Elapsed         : {qr['elapsed_sec']}s")
    print(f"   Labels          : {qr['label_distribution']}")