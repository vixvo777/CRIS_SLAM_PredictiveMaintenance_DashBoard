# ============================================================
#  LocoIntel — etl/fault_labeling.py
#  Merge fault records ↔ signal data by loco + timestamp.
#  Create labeled pre-fault windows for ML training.
# ============================================================

import pandas as pd
import numpy as np
import logging
from config.settings import (
    SIGNAL_TIME_COL,
    FAULT_MATCH_TOLERANCE_SEC,
    PRE_FAULT_WINDOW_MIN,
    POST_FAULT_WINDOW_MIN,
)

logger = logging.getLogger(__name__)


# ════════════════════════════════════════════════════════════
#  FAULT ↔ SIGNAL MERGE
# ════════════════════════════════════════════════════════════

def merge_fault_signal(
    signal_df: pd.DataFrame,
    fault_df:  pd.DataFrame,
) -> pd.DataFrame:
    """
    Join fault records to the nearest signal row within tolerance.
    Uses vectorized pd.merge_asof per loco — much faster than row iteration.
    """
    logger.info("Merging fault ↔ signal data (vectorized merge_asof)...")

    signal_df = signal_df.copy()
    signal_df["locoid"] = signal_df["locoid"].astype(str).str.strip()

    fault_valid = fault_df.dropna(subset=["fault_datetime"]).copy()
    fault_valid["locoid"] = fault_valid["locoid"].astype(str).str.strip()
    logger.info(f"  Valid faults for matching: {len(fault_valid)}/{len(fault_df)}")

    # Prepare columns on signal side
    signal_df["matched_fault_id"]       = None
    signal_df["matched_fault_text"]     = None
    signal_df["matched_fault_category"] = None
    signal_df["fault_match_delta_sec"]  = np.nan

    tolerance = pd.Timedelta(seconds=FAULT_MATCH_TOLERANCE_SEC)
    match_count = 0

    for loco_id, sig_group in signal_df.groupby("locoid"):
        flt_group = fault_valid[fault_valid["locoid"] == loco_id].copy()
        if flt_group.empty:
            continue

        sig_sorted = sig_group.sort_values(SIGNAL_TIME_COL)
        flt_sorted = flt_group.sort_values("fault_datetime")

        # merge_asof: for each fault find nearest signal row
        merged = pd.merge_asof(
            flt_sorted[["LFDId", "fault_datetime", "FaultText", "fault_category"]],
            sig_sorted[[SIGNAL_TIME_COL]].reset_index(),
            left_on="fault_datetime",
            right_on=SIGNAL_TIME_COL,
            direction="nearest",
            tolerance=tolerance,
        )

        for _, row in merged.dropna(subset=["index"]).iterrows():
            idx = int(row["index"])
            delta = abs((row["fault_datetime"] - row[SIGNAL_TIME_COL]).total_seconds())
            signal_df.loc[idx, "matched_fault_id"]       = row["LFDId"]
            signal_df.loc[idx, "matched_fault_text"]     = row["FaultText"]
            signal_df.loc[idx, "matched_fault_category"] = row["fault_category"]
            signal_df.loc[idx, "fault_match_delta_sec"]  = delta
            match_count += 1

    no_match_count = len(fault_valid) - match_count
    logger.info(f"  Matched: {match_count} faults | Unmatched: {no_match_count} faults")
    logger.info(f"  Match rate: {match_count / max(1, len(fault_valid)):.1%}")
    return signal_df


# ════════════════════════════════════════════════════════════
#  LABELED TRAINING WINDOWS
# ════════════════════════════════════════════════════════════

def create_labeled_windows(
    merged_df:        pd.DataFrame,
    fault_df:         pd.DataFrame,
    window_min_before: int = PRE_FAULT_WINDOW_MIN,
    window_min_after:  int = POST_FAULT_WINDOW_MIN,
) -> pd.DataFrame:
    """
    For each fault event, extract the signal window before it
    and label every row in that window with the upcoming fault.

    Label logic:
      - Rows within [fault_time - window_min_before, fault_time + window_min_after]
        → labeled with that fault's category
      - Rows with no fault within the next window_min_before minutes
        → labeled "normal"

    This produces a training-ready dataset where:
      - `label`             = fault_category or "normal"
      - `minutes_to_fault`  = how many minutes until the next fault (NaN if normal)

    Args:
        merged_df:         Cleaned signal data (with matched_fault_* columns)
        fault_df:          Cleaned fault data
        window_min_before: Minutes before fault to label as fault-approaching
        window_min_after:  Buffer minutes after fault time

    Returns:
        Training-ready labeled DataFrame
    """
    logger.info(f"Creating labeled windows | pre={window_min_before}min | post={window_min_after}min")

    df = merged_df.copy()
    df["label"]            = "normal"
    df["minutes_to_fault"] = np.nan
    df["fault_label_id"]   = np.nan    # which fault event caused this label

    fault_valid = fault_df.dropna(subset=["fault_datetime"]).copy()

    label_counts = {"normal": 0}
    window_before = pd.Timedelta(minutes=window_min_before)
    window_after  = pd.Timedelta(minutes=window_min_after)

    for _, fault_row in fault_valid.iterrows():
        loco      = str(fault_row["locoid"])
        f_time    = fault_row["fault_datetime"]
        category  = fault_row["fault_category"]
        fault_id  = fault_row["LFDId"]

        # Signal rows for this loco in the pre-fault window
        loco_mask   = df["locoid"].astype(str) == loco
        time_mask   = (
            (df[SIGNAL_TIME_COL] >= f_time - window_before) &
            (df[SIGNAL_TIME_COL] <= f_time + window_after)
        )
        window_mask = loco_mask & time_mask

        if window_mask.sum() == 0:
            continue

        # Compute minutes to fault for each row in window
        mins_to_fault = (
            (f_time - df.loc[window_mask, SIGNAL_TIME_COL])
            .dt.total_seconds() / 60
        )

        # Only label rows BEFORE the fault (positive minutes_to_fault)
        pre_fault_mask = window_mask & (
            df[SIGNAL_TIME_COL] <= f_time + window_after
        )

        df.loc[pre_fault_mask, "label"]            = category
        df.loc[pre_fault_mask, "minutes_to_fault"] = mins_to_fault[pre_fault_mask]
        df.loc[pre_fault_mask, "fault_label_id"]   = fault_id

        label_counts[category] = label_counts.get(category, 0) + pre_fault_mask.sum()

    label_counts["normal"] = (df["label"] == "normal").sum()

    logger.info("  Label distribution:")
    for cat, cnt in label_counts.items():
        logger.info(f"    {cat:25s}: {cnt:,} rows")

    total = len(df)
    fault_rows = (df["label"] != "normal").sum()
    logger.info(f"  Total rows: {total:,} | Fault-approaching: {fault_rows:,} ({fault_rows/total:.1%})")

    return df


# ════════════════════════════════════════════════════════════
#  QUALITY REPORT
# ════════════════════════════════════════════════════════════

def generate_merge_quality_report(
    merged_df:  pd.DataFrame,
    fault_df:   pd.DataFrame,
    labeled_df: pd.DataFrame,
) -> dict:
    """
    Generate a dict summarizing the quality of the merge + labeling process.
    Use this to validate the pipeline before training models.
    """
    total_faults    = len(fault_df)
    matched_faults  = merged_df["matched_fault_id"].notna().sum()
    unmatched       = total_faults - matched_faults

    report = {
        "total_signal_rows":    len(merged_df),
        "total_fault_records":  total_faults,
        "matched_faults":       int(matched_faults),
        "unmatched_faults":     int(unmatched),
        "match_rate_pct":       round(matched_faults / max(1, total_faults) * 100, 2),
        "avg_match_delta_sec":  round(merged_df["fault_match_delta_sec"].mean(), 2),
        "label_distribution":   labeled_df["label"].value_counts().to_dict(),
        "locos_with_data":      sorted(labeled_df["locoid"].astype(str).unique().tolist()),
        "date_range": {
            "start": str(labeled_df[SIGNAL_TIME_COL].min()),
            "end":   str(labeled_df[SIGNAL_TIME_COL].max()),
        },
    }

    logger.info("── Merge Quality Report ─────────────────────────────")
    for k, v in report.items():
        logger.info(f"  {k}: {v}")
    logger.info("─────────────────────────────────────────────────────")

    return report
