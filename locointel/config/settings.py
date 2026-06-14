# ============================================================
#  LocoIntel — config/settings.py
# ============================================================

import os

# ── Database ────────────────────────────────────────────────
        # NEW RMS table name
# CSV file names (used when loading directly from files)
SIGNAL_CSV_NAME = "31604_signal.csv"
FAULT_CSV_NAME  = "31604_fault.csv"

# ── Output Paths ────────────────────────────────────────────
OUTPUT_DIR        = "D:/COding/Slam/SLAM PROJECT/locointel/output"
CLEAN_SIGNAL_PATH = "D:/COding/Slam/SLAM PROJECT/locointel/output/clean_signals.parquet"
CLEAN_FAULT_PATH  = "D:/COding/Slam/SLAM PROJECT/locointel/output/clean_faults.parquet"
MERGED_PATH       = "D:/COding/Slam/SLAM PROJECT/locointel/output/merged_labeled.parquet"
FEATURES_PATH     = "D:/COding/Slam/SLAM PROJECT/locointel/output/features.parquet"

# ── Timestamp Configuration ─────────────────────────────────
#
#  NEW RMS FORMAT (both tables):
#    LPSSlamRecordDate (signal): "13-06-2025  15:28:07"
#    LFDSlamRecordDate (fault):  "13-06-2025  15:28:20"
#
#  This is the PRIMARY timestamp column for both tables.
#  We parse both with the same format: "%d-%m-%Y  %H:%M:%S"
#  After parsing → stored in a unified column called "devicetime"

SIGNAL_RAW_TS_COL  = "devicetime"   # raw column in signal CSV/table
FAULT_RAW_TS_COL   = "faulttime"   # raw column in fault CSV/table
UNIFIED_TS_COL     = "devicetime"          # after parsing, both use this name

# Primary timestamp format for RMS files (DD-MM-YYYY  HH:MM:SS)
RMS_DATETIME_FORMAT = "%d-%m-%Y  %H:%M:%S"

# Fallback formats tried in order if primary fails
RMS_DATETIME_FALLBACKS = [
    "%d-%m-%Y %H:%M:%S",       # single space variant
    "%d-%m-%Y  %H:%M",         # RMS without seconds (double space)
    "%d-%m-%Y %H:%M",          # RMS without seconds (single space)
    "%Y-%m-%d %H:%M:%S",       # ISO format
    "%Y-%m-%d %H:%M:%S.%f",    # ISO with microseconds
    "%Y-%m-%d %H:%M",    # ISO with microseconds
]

# Max seconds between a fault timestamp and nearest signal row
FAULT_MATCH_TOLERANCE_SEC = 300   # 60s tolerance for RMS (slightly relaxed)

# Pre-fault window for labeling
PRE_FAULT_WINDOW_MIN  = 60
POST_FAULT_WINDOW_MIN = 5

# ── Sensor Validation Rules ─────────────────────────────────
from typing import Dict, Tuple

SENSOR_VALID_RANGES: Dict[str, Tuple[float, float]] = {
    "gpsspeed":         (0,    160),
    "xspeedloco":       (0,    160),
    "xu_battery":       (80,   135),
    "ltedemand":        (-100, 100),
    "lbedemand":        (-100, 100),
    "lt_bdem_2_3":      (-100, 100),
    "lt_bdem_1_3":      (-100, 100),
    "xadrucktr_1":      (0,    12),
    "xadrucktr_2":      (0,    12),
    "xadrucksr_1":      (0,    12),
    "xadrucksr_2":      (0,    12),
    "xpressurecv_1":    (0,    12),
    "xpressurecv_2":    (0,    12),
    "xprautobkln":      (0,    12),
    "xtempmotor1_1":    (0,    150),
    "xtempmotor2_1":    (0,    150),
    "xtempmotor3_1":    (0,    150),
    "xtempmotor1_2":    (0,    150),
    "xtempmotor2_2":    (0,    150),
    "xtempmotor3_2":    (0,    150),
    "xatmp1oeltr_1":    (0,    120),
    "xatmp1oeltr_2":    (0,    120),
    "xatmp2oeltr_1":    (0,    120),
    "xatmp2oeltr_2":    (0,    120),
    "xatmp1oelsr_1":    (0,    120),
    "xatmp1oelsr_2":    (0,    120),
    "xatmp2oelsr_1":    (0,    120),
    "xatmp2oelsr_2":    (0,    120),
    "xuprim_1":         (200,  320),
    "xiprim_1":         (0,    50),
    "xenergkwh_plus":   (0,    1_000_000),
    "xenergkwh_minus":  (0,    1_000_000),
    "xuun_bur1":        (2800, 4500),
    "xuun_bur2":        (2800, 4500),
    "xuun_bur3":        (2800, 4500),
    "nsc1_xafun":       (45,   55),
    "nsc2_xafun":       (45,   55),
    "latitude":         (6,    38),
    "longitude":        (68,   98),
    "altitude":         (-100, 4000),
    "faultnum":         (0,    9999),
}

BINARY_SIGNAL_COLS = [
    "mcab2active", "mcab1active", "mprswpan1", "mprswpan2", "mvcb_on",
    "mprswbkcyl1", "mprswbkcyl2", "mparkbkapp", "lconstspeed",
    "ltrvdirfor", "ltrvdirrev", "mprswemgbk", "bcontcompr1", "bcontcompr2",
    "mmcbbloct1", "mmcbbloct2", "mmcbpumpc1", "mmcbpumpc2",
    "mmcbpumpt1", "mmcbpumpt2", "mmcbblotm1", "mmcbblotm2",
    "mmcbblomr1", "mmcbblomr2", "mmcbmscblo1", "mmcbmscblo2",
    "mmcbtscblo1", "mmcbtscblo2",
    "bstb1_off", "bstb2_off", "bhbb1_off", "bhbb2_off",
    "bbda1_off", "bbda2_off", "bslg1_off", "bslg2_off",
    "bbur1_off", "bbur2_off", "bbur3_off", "bflg1_off", "bflg2_off",
    "mldsein_1", "mldsein_2", "msrsein_1", "msrsein_2",
    "bresvigpebk", "bvigreset", "bvigcontrol", "mvigwarn",
    "mprsw8bar", "mprswlowmr",
    "bsubs01_off", "bsubs02_off", "bsubs03_off", "bsubs04_off",
    "bsubs05_off", "bsubs06_off", "bsubs07_off", "bsubs08_off",
    "bsubs09_off", "bsubs010_off", "bsubs011_off", "bsubs012_off",
    "bsubs013_off", "bsubs014_off", "bsubs015_off", "bsubs016_off",
    "bsubs017_off", "bsubs018_off", "bsubs019_off",
    "mtrcctract1", "mtrcctract2",
    
]

MAX_FFILL_SECONDS = 30

FAULT_CATEGORIES = {
    "emergency_brake": ["air brake emergency", "vcd emergency", "emergency brake", "emg brake"],
    "traction_fault":  ["traction", "agt traction", "tractive", "tm isolation", "tm fault", "pec"],
    "power_fault":     ["vcb", "pantograph", "power", "transformer", "converter", "slg"],
    "communication_fault": ["commu", "communication", "node", "dist commu"],
    "other": [],
}

# ── Backward-compatible aliases (used throughout etl/) ───────
SIGNAL_TIME_COL  = UNIFIED_TS_COL          # "devicetime"
SIGNAL_DATE_COL  = SIGNAL_RAW_TS_COL       # "LPSSlamRecordDate"
FAULT_TIME_COL   = FAULT_RAW_TS_COL        # "LFDSlamRecordDate"
FAULT_DATE_COL   = FAULT_RAW_TS_COL        # same column for fault