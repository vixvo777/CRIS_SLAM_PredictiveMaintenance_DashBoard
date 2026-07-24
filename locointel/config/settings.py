# ============================================================
#  LocoIntel — config/settings.py
# ============================================================

import os
import re

# ── Data Source Directories ─────────────────────────────────
SIGNAL_DATA_DIR = r"E:\locointel\data\signal_data"
FAULT_DATA_DIR  = r"E:\locointel\data\fault_data"

# ── Output Paths ────────────────────────────────────────────
OUTPUT_DIR        = r"E:\locointel\output"

# Flat parquet (kept for quality report + small intermediate saves)
CLEAN_FAULT_PATH  = r"E:\locointel\output\clean_faults.parquet"
QUALITY_REPORT_PATH = r"E:\locointel\output\quality_report.json"

# Partitioned parquet — main outputs (locoid + month partitions)
SIGNAL_PARQUET_DIR  = r"E:\locointel\output\signal_parquet"
ANOMALY_SCORES_PATH = r"E:\locointel\output\anomaly_scores.parquet"

# Legacy flat paths — kept so load_outputs() doesn't break
# Point them at the new dirs; callers that read these will be updated
CLEAN_SIGNAL_PATH = SIGNAL_PARQUET_DIR   # redirect
MERGED_PATH       = SIGNAL_PARQUET_DIR   # redirect
FEATURES_PATH     = SIGNAL_PARQUET_DIR   # redirect

# ── Streaming / Chunking Config ─────────────────────────────
#  CHUNK_SIZE: max rows to read at once from a single CSV.
#  Set to None to load a whole file at once (safe if files are ≤ a few GB).
#  Set to e.g. 500_000 if individual files still exceed RAM.
CHUNK_SIZE = 1000_000  # each daily/weekly CSV is manageable whole

#  Boundary carry-forward: how many rows from the previous file to
#  prepend per locoid so rolling windows don't break at file edges.
#  Must be >= largest rolling window in feature_engineering.py (900 rows).
BOUNDARY_CARRY_ROWS = 900

# ── Locoid Validation ───────────────────────────────────────
#  Adjust the regex if your loco IDs are not purely numeric.
#  Current format: 4–12 digit numeric strings e.g. "31604", "30114"
LOCOID_VALID_REGEX = r"^\d{4,12}$"
LOCOID_MIN_LEN     = 4
LOCOID_MAX_LEN     = 12

# Known-good locoid whitelist — if populated, ONLY these IDs pass.
# Leave empty to use regex validation only.
LOCOID_WHITELIST: list = []

# ── Timestamp Configuration ─────────────────────────────────
SIGNAL_RAW_TS_COL = "devicetime"    # raw column in signal CSV
FAULT_RAW_TS_COL  = "faulttime"     # raw column in fault CSV
UNIFIED_TS_COL    = "devicetime"    # after parsing, both use this name

# Primary timestamp format for RMS files (DD-MM-YYYY  HH:MM:SS)
RMS_DATETIME_FORMAT = "%d-%m-%Y  %H:%M:%S"

# Fallback formats tried in order if primary fails
RMS_DATETIME_FALLBACKS = [
    "%d-%m-%Y %H:%M:%S",       # single space variant
    "%d-%m-%Y  %H:%M",         # RMS without seconds (double space)
    "%d-%m-%Y %H:%M",          # RMS without seconds (single space)
    "%Y-%m-%d %H:%M:%S",       # ISO format
    "%Y-%m-%d %H:%M:%S.%f",    # ISO with microseconds
    "%Y-%m-%d %H:%M",
]

# Max seconds between a fault timestamp and nearest signal row
FAULT_MATCH_TOLERANCE_SEC = 300

# Pre-fault window for labeling
PRE_FAULT_WINDOW_MIN  = 60
POST_FAULT_WINDOW_MIN = 5

# ── Fault Categories (6 target faults only) ─────────────────
#
#  DROPPED (not trained on):
#    braking_fault, cooling_fault, auxiliary_fault,
#    communication_fault, speed_sensor_fault, battery_fault
#
#  Keywords matched against errorinfo2 (case-insensitive).
#  First matching category wins; unmatched → "other".
#
FAULT_CATEGORIES = {
    "emergency_brake": [
        "emergency brake", "emg brake", "emg brk",
        "vcd emergency", "air brake emergency",
        "emergency application", "emg bp",
    ],
    "vcb_fault": [
        "vcb", "vacuum circuit breaker", "vcb trip",
        "vcb open", "vcb close fail", "vcb not closed",
    ],
    "pantograph_fault": [
        "pantograph", "pan", "panto",
        "pan1", "pan2", "mprswpan",
        "pantograph fault", "pan lowered",
    ],
    "fire_alarm": [
        "fire", "fire alarm", "fire detection",
        "smoke", "temperature high fire",
    ],
    "earth_fault": [
        "earth fault", "earth leakage", "ground fault",
        "insulation fault", "earth", "earth protection",
    ],
    "traction_fault": [
        "traction", "agt traction", "tractive",
        "tm isolation", "tm fault", "pec",
        "traction cutout", "traction motor",
        "te cutout", "traction fault",
    ],
    # catch-all — rows labeled "other" are excluded from model training
    "other": [],
}

# ── Training Window ─────────────────────────────────────────
#  Models train on this many days of history (rolling window).
#  All history is kept in Parquet; only this window is fed to the model.
TRAINING_WINDOW_DAYS = 30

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

# ── Backward-compatible aliases (used throughout etl/) ───────
SIGNAL_TIME_COL = UNIFIED_TS_COL      # "devicetime"
SIGNAL_DATE_COL = SIGNAL_RAW_TS_COL   # "devicetime"
FAULT_TIME_COL  = FAULT_RAW_TS_COL    # "faulttime"
FAULT_DATE_COL  = FAULT_RAW_TS_COL    # "faulttime"