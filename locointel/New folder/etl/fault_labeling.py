# ============================================================
#  LocoIntel — etl/fault_labeling.py
#  Merge fault records ↔ signal data by locoid + timestamp.
#  Both tables now have full datetimes → merge_asof directly.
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


def merge_fault_signal(
    signal_df: pd.DataFrame,
    fault_df:  pd.DataFrame,
) -> pd.DataFrame:
    """
    Join each fault to the nearest signal row within tolerance (same locoid).
    Uses vectorised pd.merge_asof — fast even for 1M+ rows.

    Adds to signal_df:
      matched_fault_id       (LFDId)
      matched_fault_text     (FaultText)
      matched_fault_category (fault_category)
      fault_match_delta_sec  (seconds between signal row and fault)
    """
    logger.info("Merging fault ↔ signal (merge_asof per loco)...")

    signal_df = signal_df.copy()
    signal_df["locoid"] = signal_df["locoid"].astype(str).str.strip()

    fault_valid = fault_df.dropna(subset=["fault_datetime"]).copy()
    fault_valid["locoid"] = fault_valid["locoid"].astype(str).str.strip()
    logger.info(f"  Valid faults for matching: {len(fault_valid):,}/{len(fault_df):,}")

    # Init columns
    signal_df["matched_fault_id"]       = None
    signal_df["matched_fault_text"]     = None
    signal_df["matched_fault_category"] = None
    signal_df["fault_match_delta_sec"]  = np.nan

    tolerance    = pd.Timedelta(seconds=FAULT_MATCH_TOLERANCE_SEC)
    match_count  = 0

    for loco_id, sig_grp in signal_df.groupby("locoid"):
        flt_grp = fault_valid[fault_valid["locoid"] == loco_id].copy()
        if flt_grp.empty:
            continue

        sig_sorted = sig_grp.sort_values(SIGNAL_TIME_COL)
        flt_sorted = flt_grp.sort_values("fault_datetime")
        logger.info(f"Signal Date Range: {signal_df[SIGNAL_TIME_COL].min()} to {signal_df[SIGNAL_TIME_COL].max()}")
        logger.info(f"Fault Date Range: {fault_df['fault_datetime'].min()} to {fault_df['fault_datetime'].max()}")
        merged = pd.merge_asof(
            flt_sorted[["LFDId", "fault_datetime", "FaultText", "fault_category"]],
            sig_sorted[[SIGNAL_TIME_COL]].reset_index(),   # keep original index
            left_on="fault_datetime",
            right_on=SIGNAL_TIME_COL,
            direction="nearest",
            tolerance=tolerance,
        )

        for _, row in merged.dropna(subset=["index"]).iterrows():
            idx   = int(row["index"])
            delta = abs((row["fault_datetime"] - row[SIGNAL_TIME_COL]).total_seconds())
            signal_df.loc[idx, "matched_fault_id"]       = row["LFDId"]
            signal_df.loc[idx, "matched_fault_text"]     = row["FaultText"]
            signal_df.loc[idx, "matched_fault_category"] = row["fault_category"]
            signal_df.loc[idx, "fault_match_delta_sec"]  = delta
            match_count += 1

    no_match = len(fault_valid) - match_count
    logger.info(f"  Matched: {match_count:,} | Unmatched: {no_match:,} | "
                f"Rate: {match_count / max(1, len(fault_valid)):.1%}")
    return signal_df


def create_labeled_windows(
    merged_df:         pd.DataFrame,
    fault_df:          pd.DataFrame,
    window_min_before: int = PRE_FAULT_WINDOW_MIN,
    window_min_after:  int = POST_FAULT_WINDOW_MIN,
) -> pd.DataFrame:
    """
    Label signal rows in the N-minute window before each fault event.
    Rows outside any fault window → label = "normal".

    Adds:
      label            (fault_category or "normal")
      minutes_to_fault (minutes until next fault, NaN if normal)
      fault_label_id   (LFDId of the causative fault)
    """
    logger.info(f"Labeling windows | pre={window_min_before}min | post={window_min_after}min")

    df = merged_df.copy()
    df["label"]            = "normal"
    df["minutes_to_fault"] = np.nan
    df["fault_label_id"]   = np.nan

    fault_valid  = fault_df.dropna(subset=["fault_datetime"]).copy()
    fault_valid["locoid"] = fault_valid["locoid"].astype(str).str.strip()

    w_before = pd.Timedelta(minutes=window_min_before)
    w_after  = pd.Timedelta(minutes=window_min_after)
    counts   = {}

    for _, frow in fault_valid.iterrows():
        loco     = str(frow["locoid"])
        f_time   = frow["fault_datetime"]
        category = frow["fault_category"]
        fid      = frow["LFDId"]

        loco_mask = df["locoid"].astype(str) == loco
        time_mask = (
            (df[SIGNAL_TIME_COL] >= f_time - w_before) &
            (df[SIGNAL_TIME_COL] <= f_time + w_after)
        )
        win = loco_mask & time_mask
        if not win.any():
            continue

        mins = (f_time - df.loc[win, SIGNAL_TIME_COL]).dt.total_seconds() / 60
        df.loc[win, "label"]            = category
        df.loc[win, "minutes_to_fault"] = mins.values
        df.loc[win, "fault_label_id"]   = fid
        counts[category] = counts.get(category, 0) + int(win.sum())

    counts["normal"] = int((df["label"] == "normal").sum())
    logger.info("  Label distribution:")
    for cat, n in sorted(counts.items()):
        logger.info(f"    {cat:25s}: {n:,}")
    return df


def generate_merge_quality_report(
    merged_df:  pd.DataFrame,
    fault_df:   pd.DataFrame,
    labeled_df: pd.DataFrame,
) -> dict:
    total   = len(fault_df)
    matched = int(merged_df["matched_fault_id"].notna().sum())
    report  = {
        "total_signal_rows":   len(merged_df),
        "total_fault_records": total,
        "matched_faults":      matched,
        "unmatched_faults":    total - matched,
        "match_rate_pct":      round(matched / max(1, total) * 100, 2),
        "avg_match_delta_sec": round(float(merged_df["fault_match_delta_sec"].mean()), 2),
        "label_distribution":  labeled_df["label"].value_counts().to_dict(),
        "locos_with_data":     sorted(labeled_df["locoid"].astype(str).unique().tolist()),
        "date_range": {
            "start": str(labeled_df[SIGNAL_TIME_COL].min()),
            "end":   str(labeled_df[SIGNAL_TIME_COL].max()),
        },
    }
    logger.info("── Merge Quality Report ─────────────────────────────")
    for k, v in report.items():
        logger.info(f"  {k}: {v}")
    return report