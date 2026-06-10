# ============================================================
#  LocoIntel — etl/ingestion.py
#  Load raw signal + fault data from CSV or SSMS.
# ============================================================

import pandas as pd
import logging
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

# ── Both CSVs have a proper header row ──────────────────────
# DO NOT use header=None — that drops the real header and
# promotes the first data row to column names.

def load_from_csv(
    signal_file: str,
    fault_file:  str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load signal and fault CSVs.
    Both files have a header row → use default header=0.
    """
    logger.info(f"Loading signal CSV : {signal_file}")
    sig = pd.read_csv(signal_file, low_memory=False)

    logger.info(f"Loading fault CSV  : {fault_file}")
    flt = pd.read_csv(fault_file, low_memory=False)

    logger.info(f"Signal: {len(sig):,} rows × {len(sig.columns)} cols")
    logger.info(f"Fault : {len(flt):,} rows × {len(flt.columns)} cols")
    logger.info(f"Signal columns (last 5): {list(sig.columns[-5:])}")
    logger.info(f"Fault  columns         : {list(flt.columns)}")
    return sig, flt


# ── SSMS connection (optional — kept for production use) ────
