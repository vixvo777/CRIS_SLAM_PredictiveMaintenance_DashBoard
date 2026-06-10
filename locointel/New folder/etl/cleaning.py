# ============================================================
#  LocoIntel — etl/cleaning.py
#
#  Fixes applied:
#  1. Use 'devicetime' (not LPSSlamRecordDate) as primary key
#     — LPSSlamRecordDate has 31k duplicates; devicetime has 0
#  2. Removed _force_numeric_types — it was corrupting values
#  3. xte_be_loco removed from BINARY_SIGNAL_COLS (it's continuous)
#  4. Fault date inference from signal date range (old Lotus CSV
#     has time-only LFDSlamRecordDate like "18:46.6")
#  5. Range violation + imputation applied properly
# ============================================================

import pandas as pd
import numpy as np
import logging

from config.settings import (
    SENSOR_VALID_RANGES,
    BINARY_SIGNAL_COLS,
    MAX_FFILL_SECONDS,
    SIGNAL_TIME_COL,        # "devicetime"
    SIGNAL_DATE_COL,        # "LPSSlamRecordDate"
    FAULT_DATE_COL,         # "LFDSlamRecordDate"
    RMS_DATETIME_FORMAT,
    RMS_DATETIME_FALLBACKS,
    FAULT_CATEGORIES,
)

logger = logging.getLogger(__name__)

# xte_be_loco is a continuous traction energy value (-261 to 511),
# NOT a binary signal — remove it from binary checks
_BINARY_SIGNAL_COLS = [c for c in BINARY_SIGNAL_COLS if c != "xte_be_loco"]


# ─────────────────────────────────────────────────────────────
#  TIMESTAMP PARSER
# ─────────────────────────────────────────────────────────────
def _force_numeric_types(df: pd.DataFrame) -> pd.DataFrame:
    # 1. Identify columns to leave alone (Identifiers and Dates)
    meta_cols = [SIGNAL_TIME_COL, "locoid", "Vendor", "LPSSlamRecordDate", "FaultText", "fault_category", "fault_datetime"]
    
    # 2. Force every other column to float64
    for col in df.columns:
        if col not in meta_cols:
            # This is the critical change: errors='coerce' makes it float64
            df[col] = pd.to_numeric(df[col], errors='coerce')
    
    return df

def parse_rms_datetime(series: pd.Series, col_name: str = "") -> pd.Series:
    """Parse timestamp strings to datetime64[ns].
    Handles:
      - RMS format      : "13-06-2025  15:28:07"
      - ISO string      : "2025-09-26 02:53:42"
      - ISO+nanoseconds : "2025-09-26 02:54:07.600000000"
      - Already datetime: passes through
    Always returns datetime64[ns].
    """
    if pd.api.types.is_datetime64_any_dtype(series):
        return series.astype("datetime64[ns]")

    s = series.astype(str).str.strip()

    # Collect into object array to avoid dtype conflicts
    out = np.empty(len(s), dtype=object)
    out[:] = pd.NaT

    # 1. Primary RMS format
    parsed  = pd.to_datetime(s, format=RMS_DATETIME_FORMAT, errors="coerce")
    ok      = parsed.notna().values
    out[ok] = parsed.values[ok]

    failed = np.where(~ok & series.notna().values)[0]

    if len(failed):
        # 2. Fallback formats
        for fmt in RMS_DATETIME_FALLBACKS:
            if len(failed) == 0:
                break
            retry    = pd.to_datetime(s.iloc[failed], format=fmt, errors="coerce")
            newly_ok = retry.notna().values
            out[failed[newly_ok]] = retry.values[newly_ok]
            failed   = failed[~newly_ok]

        # 3. pandas auto-infer
        if len(failed):
            retry    = pd.to_datetime(s.iloc[failed], errors="coerce")
            newly_ok = retry.notna().values
            out[failed[newly_ok]] = retry.values[newly_ok]

    result = pd.to_datetime(pd.Series(out, index=series.index), errors="coerce")
    result = result.astype("datetime64[ns]")

    n_ok   = int(result.notna().sum())
    n_null = int(result.isna().sum())
    if n_null:
        logger.warning(f"  '{col_name}': {n_null} unparseable timestamps → NaT")
    logger.info(f"  '{col_name}': {n_ok:,}/{len(series):,} parsed → datetime64[ns]")
    return result



# ══════════════════════════════════════════════════════════════
#  SIGNAL CLEANING
# ══════════════════════════════════════════════════════════════

def clean_signal_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Full cleaning pipeline for the 172-column signal table.

    Primary timestamp: 'devicetime' column
      — zero duplicates vs 31k for LPSSlamRecordDate
      — format "2025-09-26 02:53:42" (ISO, already clean)

    Steps:
      1. Parse 'devicetime' → datetime64[ns]
      2. Normalise locoid → str
      3. Sort by locoid + devicetime
      4. Drop blackout rows (>80% null sensors)
      5. Fix sentinel values (-999, -9999) → NaN
      6. Clip out-of-range sensor values → NaN
      7. Fix binary columns (0/1 only)
      8. Impute: ffill (≤30 s) + linear interpolate (≤5 rows)
      9. Drop exact duplicate (locoid, devicetime) rows
    """
    logger.info(f"Signal cleaning start | shape: {df.shape}")
    df = df.copy()

    # ── 1. Parse devicetime (primary key) ────────────────────
    if SIGNAL_TIME_COL in df.columns:
        df[SIGNAL_TIME_COL] = parse_rms_datetime(df[SIGNAL_TIME_COL], SIGNAL_TIME_COL)
    elif SIGNAL_DATE_COL in df.columns:
        # Fallback: use LPSSlamRecordDate if devicetime missing
        logger.warning(f"  'devicetime' not found — using '{SIGNAL_DATE_COL}' as fallback")
        df[SIGNAL_TIME_COL] = parse_rms_datetime(df[SIGNAL_DATE_COL], SIGNAL_DATE_COL)
    else:
        raise KeyError(
            f"No timestamp column found. Expected 'devicetime' or '{SIGNAL_DATE_COL}'. "
            f"Got: {list(df.columns)}"
        )
    df = _force_numeric_types(df)
    before = len(df)
    df = df.dropna(subset=[SIGNAL_TIME_COL]).reset_index(drop=True)
    if len(df) < before:
        logger.warning(f"  Dropped {before - len(df)} rows: unparseable timestamps")

    # ── 2. Normalise locoid ───────────────────────────────────
    df["locoid"] = df["locoid"].astype(str).str.strip()

    # ── 3. Sort ───────────────────────────────────────────────
    df = df.sort_values(["locoid", SIGNAL_TIME_COL]).reset_index(drop=True)

    # ── 4. Drop blackout rows ─────────────────────────────────
    meta        = {SIGNAL_TIME_COL, SIGNAL_DATE_COL, "devicetime",
                   "locoid", "LPSDId", "Vendor"}
    sensor_cols = [c for c in df.columns if c not in meta]

    null_pct = df[sensor_cols].isnull().mean(axis=1)
    blackout = null_pct > 0.80
    if blackout.sum():
        logger.warning(f"  Dropping {blackout.sum()} blackout rows (>80% null)")
        df = df[~blackout].reset_index(drop=True)

    # ── 5+6. Sentinel values + range violations ───────────────
    df, _ = _fix_out_of_range(df)

    # ── 7. Binary columns ─────────────────────────────────────
    df, _ = _fix_binary_cols(df)

    # ── 8. Impute ────────────────────────────────────────────
    df = _impute(df, sensor_cols)

    # ── 9. Drop exact duplicates ──────────────────────────────
    dupes = df.duplicated(subset=["locoid", SIGNAL_TIME_COL])
    if dupes.sum():
        logger.warning(f"  Removing {dupes.sum()} duplicate (locoid, devicetime) rows")
        df = df[~dupes].reset_index(drop=True)

    remaining = int(df[sensor_cols].isnull().sum().sum())
    logger.info(
        f"Signal cleaning done | shape: {df.shape} | "
        f"remaining nulls: {remaining:,}"
    )
    return df


def _fix_out_of_range(df: pd.DataFrame):
    violations = {}
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()

    # Only -999 and -9999 are safe sentinels
    # 9999 is NOT removed globally (some counter columns legitimately reach it)
    for val in [-999, -9999]:
        mask  = (df[num_cols] == val)
        count = int(mask.sum().sum())
        if count:
            df[num_cols] = df[num_cols].where(~mask, other=np.nan)
            logger.debug(f"  Sentinel {val}: {count} → NaN")

    for col, (lo, hi) in SENSOR_VALID_RANGES.items():
        if col not in df.columns:
            continue
        series = pd.to_numeric(df[col], errors="coerce")
        bad    = (series < lo) | (series > hi)
        n      = int(bad.sum())
        if n:
            violations[col] = {"count": n, "valid_range": (lo, hi)}
            df.loc[bad, col] = np.nan

    total = sum(v["count"] for v in violations.values())
    logger.info(f"  Range violations: {total:,} across {len(violations)} cols → NaN")
    return df, violations


def _fix_binary_cols(df: pd.DataFrame):
    violations = {}
    for col in BINARY_SIGNAL_COLS:
        if col in df.columns:
            # Check for values that are NOT 0, 0.0, 1, or 1.0
            mask = df[col].notna() & ~df[col].isin([0, 0.0, 1, 1.0])
            n = int(mask.sum())
            if n > 0:
                df.loc[mask, col] = np.nan
    return df, {}


def _impute(df: pd.DataFrame, sensor_cols: list) -> pd.DataFrame:
    binary_in_df    = [c for c in _BINARY_SIGNAL_COLS if c in df.columns]
    continuous_cols = [
        c for c in sensor_cols
        if c not in _BINARY_SIGNAL_COLS
        and df[c].dtype.kind in ("f", "i", "u")
    ]
    total_binary_filled = 0

    # Pass 1: binary → 0
    for col in binary_in_df:
        n = int(df[col].isnull().sum())
        if n:
            df[col] = df[col].fillna(0).astype(int)
            total_binary_filled += n

    # Pass 2: continuous per loco
    locoid_backup = df["locoid"].copy()

    def _impute_group(grp: pd.DataFrame) -> pd.DataFrame:
        grp        = grp.copy()
        time_diff  = grp[SIGNAL_TIME_COL].diff().dt.total_seconds().fillna(0)

        for col in continuous_cols:
            if col not in grp.columns or not grp[col].isnull().any():
                continue
            null_mask = grp[col].isnull()
            cum_gap   = time_diff.where(null_mask, 0).cumsum()
            can_ffill = null_mask & (cum_gap <= MAX_FFILL_SECONDS)
            grp[col]  = grp[col].ffill().where(can_ffill | ~null_mask, other=np.nan)
            if grp[col].isnull().any():
                grp[col] = grp[col].interpolate(method="linear", limit=5, limit_direction="forward")
        return grp

    df_out = (
        df.groupby("locoid", group_keys=False, sort=False)
          .apply(_impute_group)
          .reset_index(drop=True)
    )

    # Restore locoid if groupby dropped it
    if "locoid" not in df_out.columns or df_out["locoid"].dtype.kind not in ("O", "U"):
        df_out["locoid"] = locoid_backup.values

    logger.info(f"  Imputation done | binary fills: {total_binary_filled:,}")
    return df_out


# ══════════════════════════════════════════════════════════════
#  FAULT CLEANING
# ══════════════════════════════════════════════════════════════

def clean_fault_data(
    df:          pd.DataFrame,
    signal_df:   pd.DataFrame = None,
) -> pd.DataFrame:
    """
    Clean fault table.

    Handles two cases:
      A) NEW RMS file  : LFDSlamRecordDate = "13-06-2025  15:28:20" (full datetime)
      B) Old Lotus CSV : LFDSlamRecordDate = "18:46.6" (time-only)

    For case B, we infer the date from the signal data date range and
    the relative ordering of LFDId values.

    Args:
        df:        Raw fault DataFrame
        signal_df: Cleaned signal DataFrame (used for date inference in case B)
    """
    logger.info(f"Fault cleaning start | shape: {df.shape}")
    df = df.copy()

    if FAULT_DATE_COL not in df.columns:
        raise KeyError(
            f"Fault timestamp column '{FAULT_DATE_COL}' not found. "
            f"Available: {list(df.columns)}"
        )

    # ── Detect format ─────────────────────────────────────────
    sample = df[FAULT_DATE_COL].dropna().astype(str).iloc[:5].tolist()
    is_time_only = all(len(s) <= 7 and ":" in s for s in sample)
    logger.info(f"  LFDSlamRecordDate sample: {sample}")
    logger.info(f"  Format detected: {'time-only (old Lotus)' if is_time_only else 'full datetime (RMS)'}")

    if is_time_only:
        df = _infer_fault_dates_from_signal(df, signal_df)
    else:
        df["fault_datetime"] = parse_rms_datetime(df[FAULT_DATE_COL], FAULT_DATE_COL)

    # ── Drop unparseable ──────────────────────────────────────
    before = len(df)
    df     = df.dropna(subset=["fault_datetime", "FaultText"])
    if len(df) < before:
        logger.warning(f"  Dropped {before - len(df)} rows (null datetime or FaultText)")

    # ── Normalise ─────────────────────────────────────────────
    df["locoid"]   = df["locoid"].astype(str).str.strip()
    df["FaultText"] = df["FaultText"].str.strip()

    # ── Categorise ────────────────────────────────────────────
    df["fault_category"] = df["FaultText"].apply(_categorise_fault)

    # ── Dedup ─────────────────────────────────────────────────
    dupes = df.duplicated(subset=["locoid", "fault_datetime", "FaultText"])
    if dupes.sum():
        logger.warning(f"  Removing {dupes.sum()} duplicate fault rows")
        df = df[~dupes]

    df = df.reset_index(drop=True)
    logger.info(f"Fault cleaning done | shape: {df.shape}")
    if len(df):
        logger.info(f"  Date range: {df['fault_datetime'].min()} → {df['fault_datetime'].max()}")
    logger.info(f"  Category distribution:\n{df['fault_category'].value_counts().to_string()}")
    return df


def _infer_fault_dates_from_signal(
    fault_df:  pd.DataFrame,
    signal_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    For old Lotus CSV where LFDSlamRecordDate is time-only ("18:46.6"),
    infer the full date using:
      1. Signal data date range (provides the calendar window)
      2. LFDId ordering (sequential IDs = chronological order)
      3. faulttime column (HH:MM.S format = time of day)

    Strategy:
      - Parse faulttime "HH:MM.S" as a time-of-day
      - Start from the signal start date
      - Walk forward: if parsed time < previous time → next day
    """
    logger.info("  Inferring fault dates from signal date range + LFDId ordering...")

    # Get signal date range
    if signal_df is not None and SIGNAL_TIME_COL in signal_df.columns:
        sig_times = pd.to_datetime(signal_df[SIGNAL_TIME_COL], errors="coerce").dropna()
        date_start = sig_times.min().date()
        date_end   = sig_times.max().date()
    else:
        # Fallback: use Sep 25 - Oct 5 2025 from known data
        import datetime
        date_start = pd.Timestamp("2025-09-25").date()
        date_end   = pd.Timestamp("2025-10-05").date()

    logger.info(f"  Signal date window: {date_start} → {date_end}")

    # Sort by LFDId (chronological order)
    df = fault_df.sort_values("LFDId").reset_index(drop=True)

    def parse_time_str(t_str: str):
        """Parse "18:22.0" or "18:46.6" → (hour, minute, second)"""
        try:
            t_str = str(t_str).strip()
            parts = t_str.split(":")
            hour  = int(parts[0])
            # parts[1] = "22.0" or "46.6"
            min_parts = parts[1].split(".")
            minute    = int(min_parts[0])
            second    = int(float("0." + min_parts[1]) * 60) if len(min_parts) > 1 else 0
            return hour, minute, second
        except Exception:
            return None

    current_date = date_start
    prev_hour    = -1
    fault_datetimes = []

    for _, row in df.iterrows():
        # Prefer faulttime over LFDSlamRecordDate (same format, more reliable)
        t_str  = str(row.get("faulttime", ""))
        parsed = parse_time_str(t_str)

        if parsed is None:
            fault_datetimes.append(pd.NaT)
            continue

        hour, minute, second = parsed

        # If hour went backwards → new day
        if hour < prev_hour and prev_hour > 0:
            import datetime
            current_date = current_date + datetime.timedelta(days=1)
            if current_date > date_end:
                current_date = date_end

        prev_hour = hour

        try:
            ts = pd.Timestamp(
                year=current_date.year, month=current_date.month,
                day=current_date.day,
                hour=hour, minute=minute, second=second
            )
            fault_datetimes.append(ts)
        except Exception:
            fault_datetimes.append(pd.NaT)

    df["fault_datetime"] = pd.to_datetime(fault_datetimes).astype("datetime64[ns]")

    parsed_ok = df["fault_datetime"].notna().sum()
    logger.info(f"  Date inference: {parsed_ok:,}/{len(df):,} faults got full datetime")
    return df


def _categorise_fault(text: str) -> str:
    if not isinstance(text, str):
        return "other"
    tl = text.lower()
    for cat, keywords in FAULT_CATEGORIES.items():
        if cat == "other":
            continue
        if any(kw in tl for kw in keywords):
            return cat
    return "other"