# ============================================================
#  LocoIntel — etl/ingestion.py
#  Streaming ingestion from folder of CSVs.
#
#  Key design:
#    - scan_signal_files() / scan_fault_files()
#        -> sorted list of (date, Path) tuples
#    - load_signal_file(path, boundary_state)
#        -> chunk iterator + file date range
#    - load_fault_files(folder)
#        -> raw fault DataFrame (all files concatenated)
#    - update_boundary_state(df, state)
#        -> call after feature engineering to carry tail rows forward
# ============================================================

import re
import logging
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import date, datetime
from typing import Optional

from locointel.config.settings import (
    SIGNAL_DATA_DIR,
    FAULT_DATA_DIR,
    SIGNAL_TIME_COL,
    LOCOID_VALID_REGEX,
    LOCOID_WHITELIST,
    BOUNDARY_CARRY_ROWS,
    CHUNK_SIZE,
)

logger = logging.getLogger(__name__)

# ── Month name -> number map ─────────────────────────────────
_MONTH_MAP = {
    "jan": 1, "feb": 2, "mar": 3, "apr": 4,
    "may": 5, "jun": 6, "jul": 7, "aug": 8,
    "sep": 9, "oct": 10, "nov": 11, "dec": 12,
    "january": 1, "february": 2, "march": 3, "april": 4,
    "june": 6, "july": 7, "august": 8, "september": 9,
    "october": 10, "november": 11, "december": 12,
}

_RE_RANGE  = re.compile(r"_(\d{1,2})_(\d{1,2})([A-Za-z]+)(\d{4})", re.IGNORECASE)
_RE_SINGLE = re.compile(r"_(\d{1,2})([A-Za-z]+)(\d{4})",            re.IGNORECASE)
_RE_MONTH  = re.compile(r"_([A-Za-z]+)(\d{4})",                      re.IGNORECASE)


def _parse_file_date(path: Path) -> Optional[date]:
    """
    Extract the sort date from a signal or fault filename.

    Priority:
      1. Range  : rms_*_11_14April2025.csv  -> date(2025, 4, 11)
      2. Single : rms_*_01April2025.csv     -> date(2025, 4, 1)
      3. Month  : rms_*_Feb2025.csv         -> date(2025, 2, 1)

    Returns None if the filename doesn't match any known pattern.
    """
    stem = path.stem

    m = _RE_RANGE.search(stem)
    if m:
        day   = int(m.group(1))
        month = _MONTH_MAP.get(m.group(3).lower())
        year  = int(m.group(4))
        if month:
            return date(year, month, day)

    m = _RE_SINGLE.search(stem)
    if m:
        day   = int(m.group(1))
        month = _MONTH_MAP.get(m.group(2).lower())
        year  = int(m.group(3))
        if month:
            return date(year, month, day)

    m = _RE_MONTH.search(stem)
    if m:
        month = _MONTH_MAP.get(m.group(1).lower())
        year  = int(m.group(2))
        if month:
            return date(year, month, 1)

    return None


# ════════════════════════════════════════════════════════════
#  FILE SCANNERS
# ════════════════════════════════════════════════════════════

def scan_signal_files(folder: str = SIGNAL_DATA_DIR) -> list[tuple[date, Path]]:
    """
    Scan the signal_data folder and return a chronologically sorted
    list of (sort_date, Path) for every rms_signalData_*.csv found.
    """
    folder = Path(folder)
    if not folder.exists():
        raise FileNotFoundError(f"Signal data folder not found: {folder}")

    files = sorted(folder.glob("rms_signalData_*.csv"))
    logger.info(f"Found {len(files)} signal CSV(s) in {folder}")

    result = []
    for f in files:
        d = _parse_file_date(f)
        if d is None:
            logger.warning(f"  SKIP -- cannot parse date from: {f.name}")
            continue
        result.append((d, f))
        logger.debug(f"  {f.name}  ->  sort date: {d}")

    result.sort(key=lambda x: x[0])
    logger.info(f"  {len(result)} signal file(s) will be processed in order:")
    for d, f in result:
        logger.info(f"    {d}  {f.name}")
    return result


def scan_fault_files(folder: str = FAULT_DATA_DIR) -> list[tuple[date, Path]]:
    """
    Scan the fault_data folder and return a chronologically sorted
    list of (sort_date, Path) for every rms_faultData_*.csv found.

    Duplicate stems (same filename in a subfolder) are skipped after
    the first occurrence.
    """
    folder = Path(folder)
    if not folder.exists():
        raise FileNotFoundError(f"Fault data folder not found: {folder}")

    files = sorted(folder.glob("rms_faultData_*.csv"))
    logger.info(f"Found {len(files)} fault CSV(s) in {folder} (top-level only)")

    seen_stems = set()
    result     = []
    for f in files:
        if f.stem in seen_stems:
            logger.warning(f"  SKIP duplicate: {f.name}")
            continue
        seen_stems.add(f.stem)

        d = _parse_file_date(f)
        if d is None:
            logger.warning(f"  SKIP -- cannot parse date from: {f.name}")
            continue
        result.append((d, f))

    result.sort(key=lambda x: x[0])
    logger.info(f"  {len(result)} fault file(s) found:")
    for d, f in result:
        logger.info(f"    {d}  {f.name}")
    return result


# ════════════════════════════════════════════════════════════
#  LOCOID VALIDATION
# ════════════════════════════════════════════════════════════

def _validate_locoids(df: pd.DataFrame) -> pd.DataFrame:
    """
    Filter out rows with garbage locoid values.

    Rules (in order):
      1. If LOCOID_WHITELIST is populated, only those IDs pass.
      2. Otherwise, apply LOCOID_VALID_REGEX.
      3. Null / NaN / empty / 'nan' / '0' / 'none' always dropped.
    """
    original = len(df)

    df = df.copy()
    df["locoid"] = df["locoid"].astype(str).str.strip()

    bad_values = {"", "nan", "none", "null", "0", "00000", "na", "n/a", "test", "dummy"}
    null_mask  = df["locoid"].str.lower().isin(bad_values) | df["locoid"].isna()
    if null_mask.sum():
        logger.warning(f"  Locoid -- dropping {null_mask.sum()} null/sentinel rows")
        df = df[~null_mask].reset_index(drop=True)

    if LOCOID_WHITELIST:
        valid_mask = df["locoid"].isin([str(x) for x in LOCOID_WHITELIST])
        dropped    = (~valid_mask).sum()
        if dropped:
            bad_ids = df.loc[~valid_mask, "locoid"].value_counts().head(10).to_dict()
            logger.warning(f"  Locoid -- {dropped} rows not in whitelist. "
                           f"Top unknown IDs: {bad_ids}")
        df = df[valid_mask].reset_index(drop=True)
    else:
        valid_mask = df["locoid"].str.match(LOCOID_VALID_REGEX, na=False)
        dropped    = (~valid_mask).sum()
        if dropped:
            bad_ids = df.loc[~valid_mask, "locoid"].value_counts().head(10).to_dict()
            logger.warning(f"  Locoid -- {dropped} rows failed regex '{LOCOID_VALID_REGEX}'. "
                           f"Top bad IDs: {bad_ids}")
        df = df[valid_mask].reset_index(drop=True)

    kept = len(df)
    logger.info(f"  Locoid validation: {kept:,} kept / {original - kept:,} dropped "
                f"| {df['locoid'].nunique()} unique locos")
    return df


# ════════════════════════════════════════════════════════════
#  SIGNAL FILE LOADER  (chunk iterator)
# ════════════════════════════════════════════════════════════

def load_signal_file(
    path:           Path,
    boundary_state: dict,
) -> tuple:
    """
    Returns (chunk_iterator, (min_time, max_time)).

    chunk_iterator yields DataFrames one chunk at a time — never
    loads the whole file into RAM.  min/max time is estimated from
    the first 5k rows (fast peek) for file-level date filtering.
    """
    logger.info(f"Loading signal file: {path.name}")

    _chunk_size = CHUNK_SIZE or 100_000

    # ── Quick peek for date range estimate ────────────────────
    try:
        peek     = next(iter(pd.read_csv(
            path, chunksize=5000, on_bad_lines='warn', engine='python'
        )))
        logger.info(f"  Cols: {len(peek.columns)} | estimating date range from first 5k rows...")
        ts       = pd.to_datetime(peek[SIGNAL_TIME_COL], errors="coerce")
        min_time = ts.min()
        max_time = ts.max()
    except Exception:
        min_time = max_time = None

    # ── Chunk iterator ────────────────────────────────────────
    def _iter_chunks():
        reader = pd.read_csv(
            path, chunksize=_chunk_size, on_bad_lines='warn', engine='python'
        )
        first = True
        for chunk in reader:
            chunk = _validate_locoids(chunk)
            if chunk.empty:
                first = False
                continue

            chunk["_is_boundary"] = False

            # Prepend boundary carry rows only on the first chunk
            if first and boundary_state:
                carry_frames = [
                    tail for loco_id, tail in boundary_state.items()
                    if loco_id in chunk["locoid"].values
                ]
                if carry_frames:
                    carry = pd.concat(carry_frames, ignore_index=True)
                    carry["_is_boundary"] = True
                    chunk = pd.concat([carry, chunk], ignore_index=True)
                    # Ensure bool dtype survives concat
                    chunk["_is_boundary"] = chunk["_is_boundary"].fillna(False).astype(bool)

            first = False
            yield chunk

    return _iter_chunks(), (min_time, max_time)


# ════════════════════════════════════════════════════════════
#  BOUNDARY STATE HELPERS
# ════════════════════════════════════════════════════════════

def update_boundary_state(df: pd.DataFrame, state: dict) -> dict:
    """
    After feature engineering, cache the last BOUNDARY_CARRY_ROWS rows
    of each locoid so they can be prepended to the next file's first chunk.

    Call this AFTER strip_boundary_rows() — only real rows should be stored.
    """
    for loco_id, grp in df.groupby("locoid", sort=False):
        tail = grp.tail(BOUNDARY_CARRY_ROWS).copy()
        tail["_is_boundary"] = True
        state[loco_id] = tail

    logger.debug(f"  Boundary state updated: {len(state)} loco(s) cached")
    return state


def strip_boundary_rows(df: pd.DataFrame) -> pd.DataFrame:
    """
    Remove prepended boundary rows from a DataFrame.
    Call this AFTER feature engineering, BEFORE writing to Parquet.

    Casts _is_boundary to bool defensively — feature engineering
    rolling ops can silently upcast bool -> float.
    """
    if "_is_boundary" not in df.columns:
        return df
    mask = df["_is_boundary"].fillna(0).astype(bool)
    real = df[~mask].drop(columns=["_is_boundary"]).reset_index(drop=True)
    return real


# ════════════════════════════════════════════════════════════
#  FAULT FILE LOADER
# ════════════════════════════════════════════════════════════

def load_fault_files(folder: str = FAULT_DATA_DIR) -> pd.DataFrame:
    """
    Load ALL fault CSVs from the fault folder and concatenate.
    Fault data is small (event rows, not continuous signals) so
    loading everything upfront is fine.

    Deduplicates on (locoid, faulttime, errorinfo2) after concat.
    """
    file_list = scan_fault_files(folder)
    if not file_list:
        raise FileNotFoundError(f"No fault files found in {folder}")

    frames = []
    for _, fpath in file_list:
        logger.info(f"  Loading fault file: {fpath.name}")
        fdf = pd.read_csv(fpath, on_bad_lines='warn', engine='python')
        fdf["_source_file"] = fpath.name
        frames.append(fdf)

    combined = pd.concat(frames, ignore_index=True)
    logger.info(f"Fault files loaded: {len(combined):,} raw rows from {len(frames)} file(s)")

    # Dedup across files
    dedup_cols = ["locoid", "faulttime", "errorinfo2"]
    available  = [c for c in dedup_cols if c in combined.columns]
    if available:
        before   = len(combined)
        combined = combined.drop_duplicates(subset=available).reset_index(drop=True)
        if len(combined) < before:
            logger.info(f"  Deduped: {before - len(combined):,} duplicate fault rows removed")

    logger.info(f"  Final fault rows: {len(combined):,}")
    return combined


# ════════════════════════════════════════════════════════════
#  FAULT DATE-RANGE FILTER
# ════════════════════════════════════════════════════════════

def filter_faults_for_window(
    fault_df:        pd.DataFrame,
    min_time,
    max_time,
    pre_window_min:  int = 60,
    post_window_min: int = 5,
) -> pd.DataFrame:
    """
    Return only fault rows whose fault_datetime falls within the
    signal chunk's time window (expanded by the labeling windows).

    Call this AFTER clean_fault_data() has added 'fault_datetime'.
    """
    if min_time is None or max_time is None:
        return fault_df

    lo = pd.Timestamp(min_time) - pd.Timedelta(minutes=pre_window_min)
    hi = pd.Timestamp(max_time) + pd.Timedelta(minutes=post_window_min)

    mask     = (fault_df["fault_datetime"] >= lo) & (fault_df["fault_datetime"] <= hi)
    filtered = fault_df[mask].reset_index(drop=True)

    logger.debug(f"  Fault filter: {len(filtered):,}/{len(fault_df):,} rows in window "
                 f"[{lo} -> {hi}]")
    return filtered