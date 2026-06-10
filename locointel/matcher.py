import pandas as pd
import logging
from datetime import datetime
from etl.ingestion import SIGNAL_COLS, FAULT_COLS

# Set basic config for standalone use
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("matcher")

def calculate_match_rate_standalone(signal_csv, fault_csv, tolerance_sec=300):
    # 1. Configuration: Update these lists to match your CSV column order!
    

    print(f"\n--- Analyzing: {signal_csv} | {fault_csv} ---")

    # 2. Independent Loading
    # header=None is used because you mentioned your CSVs have no headers
    sig = pd.read_csv(signal_csv, header=None, names=SIGNAL_COLS,low_memory=False)
    flt = pd.read_csv(fault_csv, header=None, names=FAULT_COLS,low_memory=False)

    # 3. Normalization
    # Strip whitespace from IDs
    sig["locoid"] = sig["locoid"].astype(str).str.strip()
    flt["locoid"] = flt["locoid"].astype(str).str.strip()

    # Parse timestamps with different formats
    # Signals: 04-06-2025 12:15:34 (DD-MM-YYYY HH:MM:SS)
    sig["devicetime"] = pd.to_datetime(sig["devicetime"], format="%d-%m-%Y %H:%M:%S", errors="coerce").astype('datetime64[ns]')
    
    # Faults: ISO-like (2025-06-02 10:36:20.953)
    flt["LFDSlamRecordDate"] = pd.to_datetime(flt["LFDSlamRecordDate"], errors="coerce").astype('datetime64[ns]')

    # Drop rows that failed to parse
    sig = sig.dropna(subset=["devicetime"])
    flt = flt.dropna(subset=["LFDSlamRecordDate"])

    # 4. Sort for Merge (Critical for merge_asof)
    sig = sig.sort_values("devicetime")
    flt = flt.sort_values("LFDSlamRecordDate")

    # 5. Perform Merge (The "Windowed" Matching)
    # direction='nearest' matches the closest signal within your tolerance window
    merged = pd.merge_asof(
        sig, 
        flt, 
        left_on="devicetime", 
        right_on="LFDSlamRecordDate", 
        by="locoid", 
        direction="nearest", 
        tolerance=pd.Timedelta(seconds=tolerance_sec)
    )

    # 6. Report Findings
    matched = merged["LFDSlamRecordDate"].notna().sum()
    total = len(flt)
    rate = (matched / total) * 100 if total > 0 else 0

    print(f"Total Faults in File: {total:,}")
    print(f"Matched to Signals:   {matched:,}")
    print(f"Match Rate:           {rate:.2f}%")
    
    return merged

if __name__ == "__main__":
    # Update these paths to point to your actual CSV files
    SIGNAL_FILE = "tests/RMS_SIGNAL_DATA.csv"
    FAULT_FILE = "tests/RMS_FAULTDATA.csv"
    
    calculate_match_rate_standalone(SIGNAL_FILE, FAULT_FILE, tolerance_sec=600)

#if __name__ == "__main__":
    # Put your exact file paths here
  #  sig = "tests/Loco_process_signals_25092025_05102025.csv" 
   # flt = "tests/Lotus_LocoFaultData_25092025_05102025.csv"
  #  calculate_match_rate(sig, flt)