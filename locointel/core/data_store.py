# ============================================================
#  LocoIntel — core/data_store.py
#  In-memory data store for the FastAPI backend.
#
#  Loads cleaned signal + fault data once at startup,
#  keeps it in memory, serves all API endpoints from it.
#  Refreshes every REFRESH_INTERVAL_MIN minutes.
# ============================================================

import sys as _sys, os as _os
_PROJECT_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
if _PROJECT_ROOT not in _sys.path:
    _sys.path.insert(0, _PROJECT_ROOT)

import pandas as pd
import numpy as np
import logging
import threading
import time
from pathlib import Path
from typing import Optional
from datetime import datetime

from locointel.core.health_score import compute_health_timeseries, get_fleet_health, get_health_trend
from locointel.config.settings   import CLEAN_SIGNAL_PATH, CLEAN_FAULT_PATH, FEATURES_PATH

logger = logging.getLogger(__name__)
 
REFRESH_INTERVAL_MIN = 10    # re-read parquet files every 10 minutes
 
 
class LocoDataStore:
    """
    Singleton data store. All API routes read from this.
    Thread-safe refresh in background.
    """
 
    def __init__(self):
        self._signal_df:  Optional[pd.DataFrame] = None
        self._fault_df:   Optional[pd.DataFrame] = None
        self._health_df:  Optional[pd.DataFrame] = None
        self._last_loaded: Optional[datetime]    = None
        self._lock = threading.RLock()
 
    # ── Load / Refresh ───────────────────────────────────────
 
    def load(self, signal_path: str = None, fault_path: str = None):
        """Load data from Parquet files (output of Phase 1 pipeline)."""
        sig_path = signal_path or CLEAN_SIGNAL_PATH
        flt_path = fault_path  or CLEAN_FAULT_PATH
 
        logger.info(f"Looking for signal parquet : {sig_path}")
        logger.info(f"Looking for fault parquet  : {flt_path}")
        logger.info(f"Signal parquet exists      : {Path(sig_path).exists()}")
        logger.info(f"Fault parquet exists       : {Path(flt_path).exists()}")
 
        if not Path(sig_path).exists():
            logger.warning(f"Parquet not found at {sig_path} — loading from CSV fallback")
            self._load_from_csv()
            return
 
        with self._lock:
            self._signal_df = pd.read_parquet(sig_path)
            self._signal_df["locoid"] = self._signal_df["locoid"].astype(str).str.strip()
            self._signal_df["devicetime"] = pd.to_datetime(self._signal_df["devicetime"], errors="coerce")
 
            if Path(flt_path).exists():
                self._fault_df = pd.read_parquet(flt_path)
                self._fault_df["locoid"] = self._fault_df["locoid"].astype(str).str.strip()
 
            logger.info(f"Loaded {len(self._signal_df):,} signal rows, "
                        f"{len(self._fault_df) if self._fault_df is not None else 0} fault rows")
 
            self._compute_health()
            self._last_loaded = datetime.now()
 
    def _load_from_csv(self):
        """
        CSV fallback — looks for CSV files in common locations.
        Place your CSV files in the 'data/' folder next to run_api.py
        or set DATA_DIR environment variable.
        """
        import os
        import glob
 
        # Search for CSV files in common locations
        search_dirs = [
            os.path.join(_PROJECT_ROOT, "data"),
            os.path.join(_PROJECT_ROOT, "output"),
            os.path.join(_PROJECT_ROOT, "tests"),
            _PROJECT_ROOT,
        ]
 
        sig_csv = None
        flt_csv = None
 
        for d in search_dirs:
            if not os.path.exists(d):
                continue
            # Signal file — look for any CSV with 'signal' in name
            for f in glob.glob(os.path.join(d, "*signal*.csv")):
                sig_csv = f
                break
            # Fault file — look for any CSV with 'fault' in name
            for f in glob.glob(os.path.join(d, "*fault*.csv")):
                flt_csv = f
                break
            if sig_csv and flt_csv:
                break
 
        if not sig_csv or not flt_csv:
            logger.error(
                "No CSV files found! Place your CSV files in the 'data/' folder:\n"
                f"  Signal: {_PROJECT_ROOT}/data/*signal*.csv\n"
                f"  Fault:  {_PROJECT_ROOT}/data/*fault*.csv\n"
                "Then restart the API."
            )
            return
 
        logger.info(f"CSV fallback: {sig_csv}")
        logger.info(f"CSV fallback: {flt_csv}")
 
        with self._lock:
            self._signal_df = pd.read_csv(sig_csv, low_memory=False)
            self._signal_df["locoid"] = self._signal_df["locoid"].astype(str).str.strip()
            self._signal_df["devicetime"] = pd.to_datetime(
                self._signal_df.get("devicetime", self._signal_df.get("LPSSlamRecordDate")),
                errors="coerce"
            )
 
            self._fault_df = pd.read_csv(flt_csv, low_memory=False)
            self._fault_df["locoid"] = self._fault_df["locoid"].astype(str).str.strip()
 
            logger.info(f"CSV fallback: {len(self._signal_df):,} signal rows")
            self._compute_health()
            self._last_loaded = datetime.now()
 
    def _compute_health(self):
        """Compute health scores on loaded data."""
        if self._signal_df is not None:
            logger.info("Computing health scores...")
            self._health_df = compute_health_timeseries(self._signal_df)
            logger.info("Health scores computed.")
 
    def start_auto_refresh(self):
        """Background thread that reloads data every N minutes."""
        def _refresh_loop():
            while True:
                time.sleep(REFRESH_INTERVAL_MIN * 60)
                logger.info("Auto-refreshing data store...")
                try:
                    self.load()
                except Exception as e:
                    logger.error(f"Auto-refresh failed: {e}")
 
        t = threading.Thread(target=_refresh_loop, daemon=True)
        t.start()
        logger.info(f"Auto-refresh started (every {REFRESH_INTERVAL_MIN} min)")
 
    # ── Accessors ────────────────────────────────────────────
 
    @property
    def signal_df(self) -> pd.DataFrame:
        with self._lock:
            return self._health_df if self._health_df is not None else self._signal_df
 
    @property
    def fault_df(self) -> pd.DataFrame:
        with self._lock:
            return self._fault_df
 
    def get_loco_ids(self) -> list[str]:
        with self._lock:
            if self._signal_df is None:
                return []
            return sorted(self._signal_df["locoid"].unique().tolist())
 
    def get_fleet_health(self) -> list[dict]:
        """Latest health snapshot for every loco — used by map."""
        with self._lock:
            if self._health_df is None:
                return []
            return get_fleet_health(self._health_df)
 
    def get_loco_health_trend(self, locoid: str, hours: int = 24) -> list[dict]:
        """Health trend for one loco over N hours."""
        with self._lock:
            if self._health_df is None:
                return []
            return get_health_trend(self._health_df, locoid, hours)
 
    def get_loco_latest(self, locoid: str) -> Optional[dict]:
        """Most recent signal row for one loco as dict."""
        with self._lock:
            if self._health_df is None:
                return None
            loco = self._health_df[self._health_df["locoid"] == str(locoid)]
            if loco.empty:
                return None
            row = loco.sort_values("devicetime").iloc[-1]
            return row.to_dict()
 
    def get_loco_route(self, locoid: str, hours: int = 6) -> list[dict]:
        """
        GPS route for one loco over last N hours.
        Downsampled to every 30 seconds for performance.
        """
        with self._lock:
            if self._signal_df is None:
                return []
            df = self._signal_df[self._signal_df["locoid"] == str(locoid)].copy()
            df = df.sort_values("devicetime")
 
            cutoff = df["devicetime"].max() - pd.Timedelta(hours=hours)
            df = df[df["devicetime"] >= cutoff]
 
            # Filter valid GPS
            df = df[df["latitude"].notna() & df["longitude"].notna()]
            df = df[(df["latitude"] != 0) & (df["longitude"] != 0)]
 
            # Downsample: every 15th row (~30s at 2s interval)
            df = df.iloc[::15]
 
            return [
             {
             "lat":        float(r["latitude"]),
              "lng":        float(r["longitude"]),
              "speed":      float(r["gpsspeed"]) if pd.notna(r.get("gpsspeed")) else 0,
              "timestamp":  str(r["devicetime"]),
             "has_fault":  bool(r.get("matched_fault_category") not in [None, float('nan'), ""]),
             "fault_text": str(r.get("matched_fault_text", "") or ""),
             "fault_cat":  str(r.get("matched_fault_category", "") or ""),
              }
             for _, r in df.iterrows()
                ]
 
    def get_fault_history(self, locoid: str = None, limit: int = 50) -> list[dict]:
        """Recent fault records, optionally filtered by loco."""
        with self._lock:
            if self._fault_df is None:
                return []
            df = self._fault_df.copy()
            if locoid:
                df = df[df["locoid"] == str(locoid)]
 
            # Sort by fault_datetime if available, else use order
            if "fault_datetime" in df.columns:
                df = df.sort_values("fault_datetime", ascending=False)
 
            df = df.head(limit)
            results = []
            for _, r in df.iterrows():
                results.append({
                    "fault_id":       str(r.get("LFDId", "")),
                    "locoid":         str(r["locoid"]),
                    "fault_text":     str(r.get("FaultText", "")),
                    "fault_category": str(r.get("fault_category", "other")),
                    "fault_time":     str(r.get("fault_datetime", r.get("faulttime", ""))),
                    "processor_id":   str(r.get("processorid", "")),
                })
            return results
 
    def get_status_summary(self) -> dict:
        """Quick fleet summary: counts by status."""
        fleet = self.get_fleet_health()
        counts = {"GOOD": 0, "WARNING": 0, "CRITICAL": 0}
        for loco in fleet:
            s = loco["health"]["status"]
            counts[s] = counts.get(s, 0) + 1
        return {
            "total_locos":    len(fleet),
            "status_counts":  counts,
            "last_updated":   str(self._last_loaded) if self._last_loaded else None,
        }
 
 
# ── Global singleton ─────────────────────────────────────────
store = LocoDataStore()