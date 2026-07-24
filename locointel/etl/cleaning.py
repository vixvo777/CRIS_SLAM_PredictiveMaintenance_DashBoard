# ============================================================
#  LocoIntel — etl/cleaning.py
#
#  Changes from original:
#  1. Locoid validation moved here (was split across ingestion)
#     — after str.strip(), bad IDs are dropped with a warning
#  2. _impute() is chunk-safe: groupby per locoid, ffill ≤30s,
#     interpolate ≤5 rows — all local, no global stats needed
#  3. _is_boundary column preserved throughout (not touched here)
#  4. Everything else identical to original
# ============================================================

import pandas as pd
import numpy as np
import logging
import re

from locointel.config.settings import (
    SENSOR_VALID_RANGES,
    BINARY_SIGNAL_COLS,
    MAX_FFILL_SECONDS,
    SIGNAL_TIME_COL,
    SIGNAL_DATE_COL,
    FAULT_DATE_COL,
    RMS_DATETIME_FORMAT,
    RMS_DATETIME_FALLBACKS,
    FAULT_CATEGORIES,
    LOCOID_VALID_REGEX,
    LOCOID_WHITELIST,
)

logger = logging.getLogger(__name__)

# xte_be_loco is continuous (-261 to 511), NOT binary
_BINARY_SIGNAL_COLS = [c for c in BINARY_SIGNAL_COLS if c != "xte_be_loco"]


# ─────────────────────────────────────────────────────────────
#  TIMESTAMP PARSER  (unchanged)
# ─────────────────────────────────────────────────────────────

def parse_rms_datetime(series: pd.Series, col_name: str = "") -> pd.Series:
    """
    Parse timestamp strings to datetime64[ns].
    Handles:
      - RMS format      : "13-06-2025  15:28:07"
      - ISO string      : "2025-09-26 02:53:42"
      - ISO+nanoseconds : "2025-09-26 02:54:07.600000000"
      - Already datetime: passes through
    """
    if pd.api.types.is_datetime64_any_dtype(series):
        return series.astype("datetime64[ns]")

    s   = series.astype(str).str.strip()
    out = np.empty(len(s), dtype=object)
    out[:] = pd.NaT

    # 1. Primary RMS format
    parsed = pd.to_datetime(s, format=RMS_DATETIME_FORMAT, errors="coerce")
    ok     = parsed.notna().values
    out[ok] = parsed.values[ok]

    failed = np.where(~ok & series.notna().values)[0]

    if len(failed):
        # 2. Fallback formats
        for fmt in RMS_DATETIME_FALLBACKS:
            if not len(failed):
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


# ─────────────────────────────────────────────────────────────
#  LOCOID VALIDATION  (new — called inside clean_signal_data)
# ─────────────────────────────────────────────────────────────

def _validate_locoids(df: pd.DataFrame) -> pd.DataFrame:
    """
    Drop rows with invalid locoid values.

    Rules (applied in order):
      1. Null / empty / known sentinel strings → always dropped
      2. If LOCOID_WHITELIST is populated → only those IDs pass
      3. Otherwise → LOCOID_VALID_REGEX must match

    The '_is_boundary' column (if present) is preserved so boundary
    carry rows aren't accidentally counted as new bad IDs.
    """
    original = len(df)

    # Already normalised to str by caller; just lowercase for bad-value check
    bad_values = {"", "nan", "none", "null", "0", "00000", "na", "n/a", "test", "dummy"}
    null_mask  = df["locoid"].str.lower().isin(bad_values)
    if null_mask.sum():
        logger.warning(f"  Locoid: dropping {null_mask.sum():,} null/sentinel rows")
        df = df[~null_mask].reset_index(drop=True)

    if LOCOID_WHITELIST:
        valid_mask = df["locoid"].isin([str(x) for x in LOCOID_WHITELIST])
        dropped    = (~valid_mask).sum()
        if dropped:
            bad_ids = df.loc[~valid_mask, "locoid"].value_counts().head(10).to_dict()
            logger.warning(f"  Locoid: {dropped:,} rows not in whitelist — "
                           f"top unknown: {bad_ids}")
        df = df[valid_mask].reset_index(drop=True)
    else:
        valid_mask = df["locoid"].str.match(LOCOID_VALID_REGEX, na=False)
        dropped    = (~valid_mask).sum()
        if dropped:
            bad_ids = df.loc[~valid_mask, "locoid"].value_counts().head(10).to_dict()
            logger.warning(f"  Locoid: {dropped:,} rows failed regex — "
                           f"top bad IDs: {bad_ids}")
        df = df[valid_mask].reset_index(drop=True)

    kept = len(df)
    logger.info(f"  Locoid validation: {kept:,} kept / {original - kept:,} dropped "
                f"| {df['locoid'].nunique()} unique locos in chunk")
    return df


# ══════════════════════════════════════════════════════════════
#  SIGNAL CLEANING
# ══════════════════════════════════════════════════════════════

def clean_signal_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Full cleaning pipeline for the 172-column signal table.
    Safe to call on a single-file chunk (no global state used).

    Steps:
      1. Parse 'devicetime' → datetime64[ns]
      2. Normalise locoid → str, validate, drop bad rows  ← NEW
      3. Sort by locoid + devicetime
      4. Drop blackout rows (>80% null sensors)
      5. Fix sentinel values (-999, -9999) → NaN
      6. Clip out-of-range sensor values → NaN
      7. Fix binary columns (0/1 only)
      8. Impute: ffill (≤30 s) + linear interpolate (≤5 rows), per loco
      9. Drop exact duplicate (locoid, devicetime) rows
      _is_boundary column is preserved throughout and never modified.
    """
    logger.info(f"Signal cleaning start | shape: {df.shape}")
    df = df.copy()

    # Preserve boundary flag if present
    has_boundary_col = "_is_boundary" in df.columns

    # ── 1. Parse devicetime ───────────────────────────────────
    if SIGNAL_TIME_COL in df.columns:
        df[SIGNAL_TIME_COL] = parse_rms_datetime(df[SIGNAL_TIME_COL], SIGNAL_TIME_COL)
    elif SIGNAL_DATE_COL in df.columns:
        logger.warning(f"  'devicetime' missing — using '{SIGNAL_DATE_COL}' as fallback")
        df[SIGNAL_TIME_COL] = parse_rms_datetime(df[SIGNAL_DATE_COL], SIGNAL_DATE_COL)
    else:
        raise KeyError(
            f"No timestamp column found. Expected 'devicetime' or '{SIGNAL_DATE_COL}'. "
            f"Got: {list(df.columns)}"
        )

    before = len(df)
    df = df.dropna(subset=[SIGNAL_TIME_COL]).reset_index(drop=True)
    if len(df) < before:
        logger.warning(f"  Dropped {before - len(df):,} rows: unparseable timestamps")

    # ── 2. Normalise + validate locoid  ──────────────────────
    df["locoid"] = df["locoid"].astype(str).str.strip()
    df = _validate_locoids(df)          # ← NEW: drops bad IDs with logging

    if df.empty:
        logger.warning("  clean_signal_data: chunk is empty after locoid validation")
        return df

    # ── 3. Sort ───────────────────────────────────────────────
    # Sort boundary rows before real rows within same (locoid, time)
    # so carry-forward rows appear first and ffill works correctly.
    sort_cols = ["locoid", SIGNAL_TIME_COL]
    if has_boundary_col:
        df = df.sort_values(sort_cols + ["_is_boundary"],
                            ascending=[True, True, False]).reset_index(drop=True)
    else:
        df = df.sort_values(sort_cols).reset_index(drop=True)

    # ── 4. Drop blackout rows ─────────────────────────────────
    meta_cols   = {SIGNAL_TIME_COL, SIGNAL_DATE_COL, "devicetime",
                   "locoid", "LFDId", "Vendor", "LPSDId",
                   "LPSSlamRecordDate", "_is_boundary", "_source_file"}
    sensor_cols = [c for c in df.columns if c not in meta_cols]

    null_pct = df[sensor_cols].isnull().mean(axis=1)
    blackout  = null_pct > 0.80
    if blackout.sum():
        logger.warning(f"  Dropping {blackout.sum():,} blackout rows (>80% null sensors)")
        df = df[~blackout].reset_index(drop=True)

    # ── 5+6. Sentinel values + range violations ───────────────
    df, _ = _fix_out_of_range(df)

    # ── 7. Binary columns ─────────────────────────────────────
    df, _ = _fix_binary_cols(df)

    # ── 8. Impute (per loco, chunk-safe) ─────────────────────
    df = _impute(df, sensor_cols)

    # ── 9. Drop exact duplicates ──────────────────────────────
    # Keep boundary rows even if they share a timestamp with real rows
    real_mask = ~df["_is_boundary"] if has_boundary_col else pd.Series(True, index=df.index)
    dupes     = df.duplicated(subset=["locoid", SIGNAL_TIME_COL]) & real_mask
    if dupes.sum():
        logger.warning(f"  Removing {dupes.sum():,} duplicate (locoid, devicetime) rows")
        df = df[~dupes].reset_index(drop=True)

    remaining = int(df[sensor_cols].isnull().sum().sum())
    logger.info(
        f"Signal cleaning done | shape: {df.shape} | "
        f"remaining nulls: {remaining:,}"
    )
    return df


# ─────────────────────────────────────────────────────────────
#  INTERNAL HELPERS  (unchanged from original)
# ─────────────────────────────────────────────────────────────

def _fix_out_of_range(df: pd.DataFrame):
    violations = {}
    num_cols   = df.select_dtypes(include=[np.number]).columns.tolist()

    for val in [-999, -9999]:
        mask  = (df[num_cols] == val)
        count = int(mask.sum().sum())
        if count:
            df[num_cols] = df[num_cols].where(~mask, other=np.nan)
            logger.debug(f"  Sentinel {val}: {count:,} → NaN")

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
    for col in _BINARY_SIGNAL_COLS:
        if col not in df.columns:
            continue
        bad = df[col].notna() & ~df[col].isin([0, 1, 0.0, 1.0])
        n   = int(bad.sum())
        if n:
            violations[col] = n
            df.loc[bad, col] = np.nan
    if violations:
        logger.info(f"  Binary violations: {sum(violations.values()):,} "
                    f"across {len(violations)} cols → NaN")
    return df, violations


def _impute(df: pd.DataFrame, sensor_cols: list) -> pd.DataFrame:
    """
    Per-loco imputation — chunk-safe (no global stats).
    Binary cols → fill 0.
    Continuous cols → ffill ≤30 s, then linear interpolate ≤5 rows.
    The '_is_boundary' rows participate in ffill so the real rows
    that follow them get carried values across the file boundary.
    """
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
        grp       = grp.copy()
        time_diff = grp[SIGNAL_TIME_COL].diff().dt.total_seconds().fillna(0)

        for col in continuous_cols:
            if col not in grp.columns or not grp[col].isnull().any():
                continue
            null_mask = grp[col].isnull()
            cum_gap   = time_diff.where(null_mask, 0).cumsum()
            can_ffill = null_mask & (cum_gap <= MAX_FFILL_SECONDS)
            grp[col]  = grp[col].ffill().where(can_ffill | ~null_mask, other=np.nan)
            if grp[col].isnull().any():
                grp[col] = grp[col].interpolate(
                    method="linear", limit=5, limit_direction="forward"
                )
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
#  FAULT CLEANING  (unchanged from original)
# ══════════════════════════════════════════════════════════════

def clean_fault_data(
    df:        pd.DataFrame,
    signal_df: pd.DataFrame = None,
) -> pd.DataFrame:
    """
    Clean fault table.

    Handles two cases:
      A) RMS file  : faulttime = "13-06-2025  15:28:20" (full datetime)
      B) Lotus CSV : faulttime = "18:46.6"              (time-only)

    For case B, date is inferred from the signal date range.
    """
    logger.info(f"Fault cleaning start | shape: {df.shape}")
    df = df.copy()

    if FAULT_DATE_COL not in df.columns:
        raise KeyError(
            f"Fault timestamp column '{FAULT_DATE_COL}' not found. "
            f"Available: {list(df.columns)}"
        )

    # ── Detect format ─────────────────────────────────────────
    sample       = df[FAULT_DATE_COL].dropna().astype(str).iloc[:5].tolist()
    is_time_only = all(len(s) <= 7 and ":" in s for s in sample)
    logger.info(f"  faulttime sample: {sample}")
    logger.info(f"  Format: {'time-only (Lotus)' if is_time_only else 'full datetime (RMS)'}")

    if is_time_only:
        df = _infer_fault_dates_from_signal(df, signal_df)
    else:
        df["fault_datetime"] = parse_rms_datetime(df[FAULT_DATE_COL], FAULT_DATE_COL)

    # ── Drop unparseable ──────────────────────────────────────
    before = len(df)
    df     = df.dropna(subset=["fault_datetime", "errorinfo2"])
    if len(df) < before:
        logger.warning(f"  Dropped {before - len(df):,} rows (null datetime or errorinfo2)")

    # ── Normalise ─────────────────────────────────────────────
    df["locoid"]     = df["locoid"].astype(str).str.strip()
    df["errorinfo2"] = df["errorinfo2"].astype(str).str.strip()

    # ── Categorise ────────────────────────────────────────────
    from locointel.models.fault_categories import categorise_fault as _new_categorise_fault
    df["fault_category"] = df.apply(
        lambda r: _new_categorise_fault(
            errorinfo2=r.get("errorinfo2"),
            fault_text=r.get("FaultText"),
        ),
        axis=1,
    )

    # ── Dedup ─────────────────────────────────────────────────
    dupes = df.duplicated(subset=["locoid", "fault_datetime", "errorinfo2"])
    if dupes.sum():
        logger.warning(f"  Removing {dupes.sum():,} duplicate fault rows")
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
    For old Lotus CSV where faulttime is time-only ("18:46.6"),
    infer full datetime using signal date range + LFDId ordering.
    """
    logger.info("  Inferring fault dates from signal date range + LFDId ordering...")

    if signal_df is not None and SIGNAL_TIME_COL in signal_df.columns:
        sig_times  = pd.to_datetime(signal_df[SIGNAL_TIME_COL], errors="coerce").dropna()
        date_start = sig_times.min().date()
        date_end   = sig_times.max().date()
    else:
        import datetime
        date_start = pd.Timestamp("2025-09-25").date()
        date_end   = pd.Timestamp("2025-10-05").date()

    logger.info(f"  Signal date window: {date_start} → {date_end}")

    df = fault_df.sort_values("LFDId").reset_index(drop=True)

    def parse_time_str(t_str: str):
        try:
            t_str     = str(t_str).strip()
            parts     = t_str.split(":")
            hour      = int(parts[0])
            min_parts = parts[1].split(".")
            minute    = int(min_parts[0])
            second    = int(float("0." + min_parts[1]) * 60) if len(min_parts) > 1 else 0
            return hour, minute, second
        except Exception:
            return None

    current_date    = date_start
    prev_hour       = -1
    fault_datetimes = []

    for _, row in df.iterrows():
        t_str  = str(row.get("faulttime", ""))
        parsed = parse_time_str(t_str)

        if parsed is None:
            fault_datetimes.append(pd.NaT)
            continue

        hour, minute, second = parsed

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
                hour=hour, minute=minute, second=second,
            )
            fault_datetimes.append(ts)
        except Exception:
            fault_datetimes.append(pd.NaT)

    df["fault_datetime"] = pd.to_datetime(fault_datetimes).astype("datetime64[ns]")
    parsed_ok = df["fault_datetime"].notna().sum()
    logger.info(f"  Date inference: {parsed_ok:,}/{len(df):,} faults got full datetime")
    return df