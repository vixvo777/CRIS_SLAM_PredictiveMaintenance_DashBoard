# ============================================================
#  LocoIntel — etl/cleaning.py
#  Clean signal + fault data:
#    1. Parse timestamps
#    2. Fix impossible sensor values
#    3. Handle NULLs / missing data
#    4. Validate binary signals
#    5. Remove duplicate rows
# ============================================================

import pandas as pd
import numpy as np
import logging
from config.settings import (
    SENSOR_VALID_RANGES,
    BINARY_SIGNAL_COLS,
    MAX_FFILL_SECONDS,
    SIGNAL_TIME_COL,
    SIGNAL_DATE_COL,
    FAULT_TIME_COL,
    FAULT_DATE_COL,
)

logger = logging.getLogger(__name__)


# ════════════════════════════════════════════════════════════
#  SIGNAL CLEANING
# ════════════════════════════════════════════════════════════

def clean_signal_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Full cleaning pipeline for the 172-column telemetry table.

    Steps:
      1. Parse timestamps → datetime
      2. Sort by loco + time
      3. Drop fully-null rows (blackout periods)
      4. Fix impossible sensor values → NaN
      5. Validate binary columns → NaN if not 0/1
      6. Impute: ffill (≤30s) → interpolate → flag _imputed
      7. Remove exact duplicate rows
      8. Attach a cleaning quality report

    Returns cleaned DataFrame with added columns:
      - devicetime_parsed (datetime)
      - _null_count_raw   (how many sensors were null before cleaning)
      - _imputed_cols     (list of columns that were imputed)
    """
    logger.info(f"Starting signal cleaning | shape: {df.shape}")
    df = df.copy()

    # ── Step 1: Parse timestamps ─────────────────────────────
    df = _parse_signal_timestamps(df)

    # ── Step 2: Sort by loco + time ──────────────────────────
    # Ensure locoid is string for consistent grouping
    df["locoid"] = df["locoid"].astype(str).str.strip()
    df = df.sort_values(["locoid", SIGNAL_TIME_COL]).reset_index(drop=True)

    # ── Step 3: Drop rows where >80% sensors are null ────────
    sensor_cols = [c for c in df.columns if c not in [
        "locoid", SIGNAL_TIME_COL, SIGNAL_DATE_COL, "LPSDId", "Vendor"
    ]]
    null_pct = df[sensor_cols].isnull().mean(axis=1)
    blackout_mask = null_pct > 0.8
    if blackout_mask.sum() > 0:
        logger.warning(f"Dropping {blackout_mask.sum()} blackout rows (>80% null sensors)")
    df = df[~blackout_mask].reset_index(drop=True)

    # Record raw null count before imputation
    df["_null_count_raw"] = df[sensor_cols].isnull().sum(axis=1)

    # ── Step 4: Fix impossible sensor values ─────────────────
    df, range_violations = _fix_out_of_range_values(df)

    # ── Step 5: Validate binary columns ──────────────────────
    df, binary_violations = _fix_binary_columns(df)

    # ── Step 6: Impute missing values ────────────────────────
    df, imputed_summary = _impute_missing_values(df, sensor_cols)

    # ── Step 7: Remove exact duplicates ──────────────────────
    dupes = df.duplicated(subset=["locoid", SIGNAL_TIME_COL])
    if dupes.sum() > 0:
        logger.warning(f"Removing {dupes.sum()} duplicate signal rows")
        df = df[~dupes].reset_index(drop=True)

    # ── Step 8: Log cleaning summary ─────────────────────────
    _log_cleaning_summary(df, range_violations, binary_violations, imputed_summary)

    logger.info(f"Signal cleaning done | shape: {df.shape}")
    return df


def _parse_signal_timestamps(df: pd.DataFrame) -> pd.DataFrame:
    """Parse devicetime and LPSSlamRecordDate to datetime."""
    for col in [SIGNAL_TIME_COL, SIGNAL_DATE_COL]:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce")
            null_count = df[col].isnull().sum()
            if null_count > 0:
                logger.warning(f"  {null_count} unparseable timestamps in '{col}' → NaT")

    # Use LPSSlamRecordDate as primary if devicetime has issues
    if df[SIGNAL_TIME_COL].isnull().sum() > df[SIGNAL_DATE_COL].isnull().sum():
        logger.info(f"  Using {SIGNAL_DATE_COL} as primary timestamp (fewer nulls)")
        df[SIGNAL_TIME_COL] = df[SIGNAL_DATE_COL]

    # Drop rows with no timestamp at all — unusable
    before = len(df)
    df = df.dropna(subset=[SIGNAL_TIME_COL])
    if len(df) < before:
        logger.warning(f"  Dropped {before - len(df)} rows with no parseable timestamp")

    return df


def _fix_out_of_range_values(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """
    Replace values outside physical limits with NaN.
    Also handles common sentinel values: -999, -1, 9999.
    """
    violations = {}

    # Replace common sentinel/error values with NaN first
    SENTINEL_VALUES = [-999, -9999, -1, 9999, 99999]
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    for val in SENTINEL_VALUES:
        mask = df[numeric_cols] == val
        count = mask.sum().sum()
        if count > 0:
            logger.warning(f"  Replacing {count} sentinel value(s) of {val} with NaN")
            df[numeric_cols] = df[numeric_cols].replace(val, np.nan)

    # Apply range rules
    for col, (lo, hi) in SENSOR_VALID_RANGES.items():
        if col not in df.columns:
            continue
        bad_mask = (df[col] < lo) | (df[col] > hi)
        bad_count = bad_mask.sum()
        if bad_count > 0:
            violations[col] = {
                "count": int(bad_count),
                "min_seen": float(df.loc[bad_mask, col].min()),
                "max_seen": float(df.loc[bad_mask, col].max()),
                "valid_range": (lo, hi),
            }
            df.loc[bad_mask, col] = np.nan
            logger.debug(f"  {col}: {bad_count} out-of-range values → NaN")

    total_violations = sum(v["count"] for v in violations.values())
    logger.info(f"  Range violations fixed: {total_violations} values across {len(violations)} columns")
    return df, violations


def _fix_binary_columns(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """
    Binary columns must be exactly 0 or 1.
    Any other value is treated as a transmission error → NaN.
    """
    violations = {}
    for col in BINARY_SIGNAL_COLS:
        if col not in df.columns:
            continue
        bad_mask = ~df[col].isin([0, 1, np.nan]) & df[col].notna()
        bad_count = bad_mask.sum()
        if bad_count > 0:
            violations[col] = int(bad_count)
            df.loc[bad_mask, col] = np.nan

    if violations:
        logger.info(f"  Binary violations: {sum(violations.values())} values across {len(violations)} cols")
    return df, violations


def _impute_missing_values(
    df: pd.DataFrame,
    sensor_cols: list,
) -> tuple[pd.DataFrame, dict]:
    """
    Three-pass imputation strategy per loco group:
      Pass 1 — Binary columns: fill with 0 (safe default = off)
      Pass 2 — Continuous: forward-fill up to MAX_FFILL_SECONDS gap
      Pass 3 — Continuous: linear interpolate remaining short gaps (≤5 rows)

    Remaining NaNs are left as-is (too large a gap to safely impute).
    Track which columns were imputed.
    """
    imputed_summary = {}

    binary_in_data = [c for c in BINARY_SIGNAL_COLS if c in df.columns]
    continuous_cols = [c for c in sensor_cols
                       if c not in BINARY_SIGNAL_COLS
                       and df[c].dtype in [np.float64, np.int64]]

    # -- Pass 1: Binary → fill NaN with 0 ────────────────────
    for col in binary_in_data:
        n_filled = df[col].isnull().sum()
        if n_filled > 0:
            df[col] = df[col].fillna(0).astype(int)
            imputed_summary[col] = {"method": "binary_zero_fill", "count": int(n_filled)}

    # -- Pass 2 & 3: Continuous per loco group ────────────────
    def impute_group(group: pd.DataFrame) -> pd.DataFrame:
        group = group.copy()
        # groupby passes locoid as index — restore it as column
        if "locoid" not in group.columns:
            group.insert(0, "locoid", group.index)
        time_col = SIGNAL_TIME_COL

        for col in continuous_cols:
            if group[col].isnull().sum() == 0:
                continue

            null_before = group[col].isnull().sum()

            # Build time-gap mask for ffill limit
            time_diff = group[time_col].diff().dt.total_seconds().fillna(0)

            # Forward fill only where gap ≤ MAX_FFILL_SECONDS
            ffill_vals = group[col].ffill()
            cumulative_gap = time_diff.where(group[col].isnull(), 0).cumsum()
            gap_too_large = cumulative_gap > MAX_FFILL_SECONDS
            group[col] = group[col].where(
                ~(group[col].isnull() & ~gap_too_large),
                ffill_vals
            )

            # Interpolate remaining short gaps (≤5 consecutive NaN)
            null_run = group[col].isnull()
            if null_run.sum() > 0:
                group[col] = group[col].interpolate(
                    method="linear", limit=5, limit_direction="forward"
                )

            null_after = group[col].isnull().sum()
            filled = null_before - null_after
            if filled > 0 and col not in imputed_summary:
                imputed_summary[col] = {"method": "ffill+interpolate", "count": int(filled)}

        return group

    df = df.groupby("locoid", group_keys=False, sort=False).apply(impute_group).reset_index(drop=True)

    total_imputed = sum(v["count"] for v in imputed_summary.values())
    logger.info(f"  Imputed {total_imputed:,} values across {len(imputed_summary)} columns")
    return df, imputed_summary


def _log_cleaning_summary(df, range_violations, binary_violations, imputed_summary):
    remaining_nulls = df.select_dtypes(include=[np.number]).isnull().sum().sum()
    logger.info("── Signal Cleaning Summary ─────────────────────────────")
    logger.info(f"  Final shape           : {df.shape}")
    logger.info(f"  Range violations fixed: {len(range_violations)} columns")
    logger.info(f"  Binary violations fixed: {len(binary_violations)} columns")
    logger.info(f"  Columns imputed       : {len(imputed_summary)}")
    logger.info(f"  Remaining NaN values  : {remaining_nulls:,}")
    logger.info("────────────────────────────────────────────────────────")


# ════════════════════════════════════════════════════════════
#  FAULT CLEANING
# ════════════════════════════════════════════════════════════

def clean_fault_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean fault records.

    Steps:
      1. Reconstruct full datetime from date+time columns
      2. Normalize locoid to string
      3. Drop rows with null FaultText (89 found in sample)
      4. Categorize faults into model target classes
      5. Remove exact duplicate fault events
    """
    logger.info(f"Starting fault cleaning | shape: {df.shape}")
    df = df.copy()

    # ── Step 1: Reconstruct full datetime ────────────────────
    df = _reconstruct_fault_datetime(df)

    # ── Step 2: Normalize locoid ─────────────────────────────
    df["locoid"] = df["locoid"].astype(str).str.strip()

    # ── Step 3: Drop null FaultText ──────────────────────────
    null_text = df["FaultText"].isnull().sum()
    if null_text > 0:
        logger.warning(f"  Dropping {null_text} fault rows with null FaultText")
        df = df.dropna(subset=["FaultText"])

    # Clean FaultText: strip whitespace
    df["FaultText"] = df["FaultText"].str.strip()

    # ── Step 4: Categorize fault types ───────────────────────
    df["fault_category"] = df["FaultText"].apply(_categorize_fault)

    # ── Step 5: Remove exact duplicates ──────────────────────
    dupe_cols = ["locoid", "fault_datetime", "FaultText"]
    dupes = df.duplicated(subset=dupe_cols)
    if dupes.sum() > 0:
        logger.warning(f"  Removing {dupes.sum()} duplicate fault rows")
        df = df[~dupes]

    df = df.reset_index(drop=True)
    logger.info(f"Fault cleaning done | shape: {df.shape}")
    logger.info(f"  Fault category distribution:\n{df['fault_category'].value_counts().to_string()}")
    return df


def _reconstruct_fault_datetime(df: pd.DataFrame) -> pd.DataFrame:
    """
    The fault table has time-only strings in faulttime and LFDSlamRecordDate
    (e.g. "18:22.0", "18:46.6"). We need to reconstruct full datetimes.

    Strategy:
      1. Try to parse LFDSlamRecordDate as full datetime first
      2. If that fails (it's time-only), infer date from nearby records
         using the fact that faulttime matches signal devicetime approximately
      3. Store result in 'fault_datetime' column
    """
    # Try parsing LFDSlamRecordDate as full datetime
    df["fault_datetime"] = pd.to_datetime(df[FAULT_DATE_COL], errors="coerce")

    # Check how many parsed successfully
    parsed_count = df["fault_datetime"].notna().sum()
    logger.info(f"  LFDSlamRecordDate parsed as full datetime: {parsed_count}/{len(df)}")

    # For rows where parsing failed (time-only format like "18:46.6")
    # → Parse faulttime as time, and use LFDId ordering to infer date
    failed_mask = df["fault_datetime"].isna()
    if failed_mask.sum() > 0:
        logger.warning(f"  {failed_mask.sum()} fault timestamps are time-only — applying date inference")
        df = _infer_fault_dates(df, failed_mask)

    return df


def _infer_fault_dates(df: pd.DataFrame, failed_mask: pd.Series) -> pd.DataFrame:
    """
    For time-only fault timestamps, infer the date from:
    1. Adjacent rows with full timestamps
    2. LFDId ordering (IDs are sequential and increasing with time)

    Example: faulttime "18:22.0" → try to match format "HH:MM.S"
    """
    def parse_time_only(t_str: str):
        """Parse formats like '18:22.0' or '18:46.6' → time object."""
        try:
            # Format is HH:MM.s where s is decimal seconds
            parts = str(t_str).split(":")
            hour = int(parts[0])
            min_sec = parts[1].split(".")
            minute = int(min_sec[0])
            second = int(float("0." + min_sec[1]) * 60) if len(min_sec) > 1 else 0
            return pd.Timestamp(f"2000-01-01 {hour:02d}:{minute:02d}:{second:02d}").time()
        except Exception:
            return None

    # The data window is known from LFDId sequence
    # Sort by LFDId and find date boundaries from any fully-parsed timestamps
    df = df.sort_values("LFDId").reset_index(drop=True)

    # Get reference dates from rows that DID parse
    valid_rows = df[~failed_mask & df["fault_datetime"].notna()].copy()

    if len(valid_rows) > 0:
        # Use the date of the nearest valid timestamp for failed rows
        ref_dates = valid_rows[["LFDId", "fault_datetime"]].set_index("LFDId")
        for idx in df[failed_mask].index:
            lid = df.loc[idx, "LFDId"]
            t_str = df.loc[idx, FAULT_TIME_COL]
            t = parse_time_only(t_str)
            if t is None:
                continue

            # Nearest valid LFDId
            nearest_id = ref_dates.index[pd.Series(ref_dates.index - lid).abs().argmin()]
            ref_date = ref_dates.loc[nearest_id, "fault_datetime"].date()
            df.loc[idx, "fault_datetime"] = pd.Timestamp.combine(ref_date, t)
    else:
        logger.error("  No reference timestamps found — fault dates cannot be inferred!")

    remaining = df["fault_datetime"].isna().sum()
    if remaining > 0:
        logger.warning(f"  {remaining} fault records still have no datetime — will be excluded from merging")

    return df


def _categorize_fault(fault_text: str) -> str:
    """
    Map raw FaultText to one of 5 model target categories.
    Case-insensitive keyword matching.
    """
    from config.settings import FAULT_CATEGORIES
    if not isinstance(fault_text, str):
        return "other"

    text_lower = fault_text.lower()

    for category, keywords in FAULT_CATEGORIES.items():
        if category == "other":
            continue
        if any(kw in text_lower for kw in keywords):
            return category

    return "other"
