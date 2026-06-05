# ============================================================
#  LocoIntel — etl/ingestion.py
#  Pull raw signal + fault data from SQL Server (SSMS)
# ============================================================

import pandas as pd
import pyodbc
import logging
from datetime import datetime
from typing import Optional
from config.settings import DB_CONFIG, TABLE_SIGNAL, TABLE_FAULT

logger = logging.getLogger(__name__)


# ── Connection ───────────────────────────────────────────────

def get_connection() -> pyodbc.Connection:
    """
    Create and return a pyodbc connection to SQL Server.
    Uses trusted connection (Windows Auth) if no username set,
    otherwise SQL Server auth.
    """
    cfg = DB_CONFIG
    if cfg["username"]:
        conn_str = (
            f"DRIVER={{{cfg['driver']}}};"
            f"SERVER={cfg['server']};"
            f"DATABASE={cfg['database']};"
            f"UID={cfg['username']};"
            f"PWD={cfg['password']};"
            f"Connection Timeout={cfg['timeout']};"
        )
    else:
        # Windows integrated authentication
        conn_str = (
            f"DRIVER={{{cfg['driver']}}};"
            f"SERVER={cfg['server']};"
            f"DATABASE={cfg['database']};"
            f"Trusted_Connection=yes;"
            f"Connection Timeout={cfg['timeout']};"
        )

    logger.info(f"Connecting to {cfg['server']} / {cfg['database']}")
    conn = pyodbc.connect(conn_str)
    logger.info("Connection established.")
    return conn


def test_connection() -> bool:
    """Quick connectivity check — returns True if DB is reachable."""
    try:
        conn = get_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT 1")
        conn.close()
        logger.info("Connection test passed.")
        return True
    except Exception as e:
        logger.error(f"Connection test failed: {e}")
        return False


# ── Signal Data ──────────────────────────────────────────────

def fetch_signal_data(
    loco_ids:   Optional[list] = None,
    start_date: Optional[str]  = None,   # "YYYY-MM-DD"
    end_date:   Optional[str]  = None,
    chunk_size: int = 50_000,
) -> pd.DataFrame:
    """
    Pull telemetry from signal table.
    Streams in chunks to avoid memory issues on 1.3M+ rows.

    Args:
        loco_ids:   Filter to specific locomotive IDs, e.g. [42397, 30114]
        start_date: Inclusive start date string "YYYY-MM-DD"
        end_date:   Inclusive end date string "YYYY-MM-DD"
        chunk_size: Rows per chunk

    Returns:
        Raw signal DataFrame
    """
    query = f"SELECT * FROM {TABLE_SIGNAL} WHERE 1=1"
    params = []

    if loco_ids:
        placeholders = ",".join("?" * len(loco_ids))
        query += f" AND locoid IN ({placeholders})"
        params.extend(loco_ids)

    if start_date:
        query += " AND LPSSlamRecordDate >= ?"
        params.append(start_date)

    if end_date:
        query += " AND LPSSlamRecordDate <= ?"
        params.append(end_date + " 23:59:59")

    query += " ORDER BY locoid, LPSSlamRecordDate"

    logger.info(f"Fetching signal data | query: {query[:120]}...")
    conn = get_connection()

    chunks = []
    try:
        for chunk in pd.read_sql(query, conn, params=params, chunksize=chunk_size):
            chunks.append(chunk)
            logger.debug(f"  Loaded chunk: {len(chunk)} rows")
    finally:
        conn.close()

    df = pd.concat(chunks, ignore_index=True)
    logger.info(f"Signal data loaded: {len(df):,} rows × {len(df.columns)} cols")
    return df


# ── Fault Data ───────────────────────────────────────────────

def fetch_fault_data(
    loco_ids:   Optional[list] = None,
    start_date: Optional[str]  = None,
    end_date:   Optional[str]  = None,
) -> pd.DataFrame:
    """
    Pull fault records from fault table.
    Fault table is small (7,500 rows) — loaded fully in one shot.

    Args:
        loco_ids:   Filter to specific locomotive IDs
        start_date: Inclusive start date string "YYYY-MM-DD"
        end_date:   Inclusive end date string "YYYY-MM-DD"

    Returns:
        Raw fault DataFrame
    """
    query = f"SELECT * FROM {TABLE_FAULT} WHERE 1=1"
    params = []

    if loco_ids:
        placeholders = ",".join("?" * len(loco_ids))
        query += f" AND locoid IN ({placeholders})"
        params.extend(loco_ids)

    # LFDSlamRecordDate is time-only in sample, but in DB may be full datetime
    # Use it if full datetime is available
    if start_date:
        query += " AND LFDSlamRecordDate >= ?"
        params.append(start_date)

    if end_date:
        query += " AND LFDSlamRecordDate <= ?"
        params.append(end_date + " 23:59:59")

    query += " ORDER BY locoid, LFDSlamRecordDate"

    logger.info(f"Fetching fault data...")
    conn = get_connection()
    try:
        df = pd.read_sql(query, conn, params=params)
    finally:
        conn.close()

    logger.info(f"Fault data loaded: {len(df):,} rows × {len(df.columns)} cols")
    return df


# ── CSV Fallback (for dev / offline work) ───────────────────

def load_from_csv(signal_path: str, fault_path: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load data from CSV exports instead of live SSMS.
    Useful for local development and testing without DB access.

    Returns:
        (signal_df, fault_df)
    """
    logger.info(f"Loading signal CSV: {signal_path}")
    sig = pd.read_csv(signal_path, low_memory=False)

    logger.info(f"Loading fault CSV: {fault_path}")
    flt = pd.read_csv(fault_path, low_memory=False)

    logger.info(f"CSV loaded — signal: {len(sig):,} rows | fault: {len(flt):,} rows")
    return sig, flt
