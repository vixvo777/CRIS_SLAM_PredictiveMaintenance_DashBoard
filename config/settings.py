# ============================================================
#  LocoIntel — config/settings.py
#  Central config: DB connection, paths, sensor rules
# ============================================================

from dataclasses import dataclass, field
from typing import Dict, Tuple
import os

# ── Database ────────────────────────────────────────────────
DB_CONFIG = {
    "server":   os.getenv("SSMS_SERVER",   "YOUR_SERVER_NAME"),
    "database": os.getenv("SSMS_DATABASE", "YOUR_DB_NAME"),
    "username": os.getenv("SSMS_USER",     "YOUR_USERNAME"),
    "password": os.getenv("SSMS_PASSWORD", "YOUR_PASSWORD"),
    "driver":   "ODBC Driver 17 for SQL Server",
    "timeout":  30,
}

# ── Table Names ─────────────────────────────────────────────
TABLE_SIGNAL = "Loco_process_signals"   # 172-column telemetry table
TABLE_FAULT  = "Lotus_LocoFaultData"    # fault records table

# ── Output Paths ────────────────────────────────────────────
OUTPUT_DIR          = "output"
CLEAN_SIGNAL_PATH   = f"{OUTPUT_DIR}/clean_signals.parquet"
CLEAN_FAULT_PATH    = f"{OUTPUT_DIR}/clean_faults.parquet"
MERGED_PATH         = f"{OUTPUT_DIR}/merged_labeled.parquet"
FEATURES_PATH       = f"{OUTPUT_DIR}/features.parquet"

# ── Timestamp Columns ───────────────────────────────────────
SIGNAL_TIME_COL = "devicetime"          # full datetime in signal table
SIGNAL_DATE_COL = "LPSSlamRecordDate"   # full datetime (backup)
FAULT_TIME_COL  = "faulttime"           # time-only string e.g. "18:22.0"
FAULT_DATE_COL  = "LFDSlamRecordDate"   # time-only string e.g. "18:46.6"

# Max seconds between a fault timestamp and nearest signal row
FAULT_MATCH_TOLERANCE_SEC = 30

# Window of signal data BEFORE a fault to use as training context
PRE_FAULT_WINDOW_MIN = 60   # 60 minutes before fault
POST_FAULT_WINDOW_MIN = 5   # 5 minutes after fault (for labeling buffer)

# ── Sensor Validation Rules ─────────────────────────────────
# Format: "column_name": (min_valid, max_valid)
SENSOR_VALID_RANGES: Dict[str, Tuple[float, float]] = {
    # Speed
    "gpsspeed":         (0,    160),
    "xspeedloco":       (0,    160),

    # Battery
    "xu_battery":       (80,   135),

    # Traction / braking demand  (-100 to 100 %)
    "ltedemand":        (-100, 100),
    "lbedemand":        (-100, 100),
    "lt_bdem_2_3":      (-100, 100),
    "lt_bdem_1_3":      (-100, 100),

    # Brake pressures (bar)
    "xadrucktr_1":      (0,    12),
    "xadrucktr_2":      (0,    12),
    "xadrucksr_1":      (0,    12),
    "xadrucksr_2":      (0,    12),
    "xpressurecv_1":    (0,    12),
    "xpressurecv_2":    (0,    12),
    "xprautobkln":      (0,    12),

    # Motor temperatures (°C)
    "xtempmotor1_1":    (0,    150),
    "xtempmotor2_1":    (0,    150),
    "xtempmotor3_1":    (0,    150),
    "xtempmotor1_2":    (0,    150),
    "xtempmotor2_2":    (0,    150),
    "xtempmotor3_2":    (0,    150),

    # Transformer temperatures (°C)
    "xatmp1oeltr_1":    (0,    120),
    "xatmp1oeltr_2":    (0,    120),
    "xatmp2oeltr_1":    (0,    120),
    "xatmp2oeltr_2":    (0,    120),
    "xatmp1oelsr_1":    (0,    120),
    "xatmp1oelsr_2":    (0,    120),
    "xatmp2oelsr_1":    (0,    120),
    "xatmp2oelsr_2":    (0,    120),

    # Primary voltage / current
    "xuprim_1":         (200,  320),
    "xiprim_1":         (0,    50),

    # Energy (kWh — cumulative counters, should only increase)
    "xenergkwh_plus":   (0,    1_000_000),
    "xenergkwh_minus":  (0,    1_000_000),

    # Battery voltages for BUR boards (mV range ~3000–4200)
    "xuun_bur1":        (2800, 4500),
    "xuun_bur2":        (2800, 4500),
    "xuun_bur3":        (2800, 4500),

    # Frequency
    "nsc1_xafun":       (45,   55),
    "nsc2_xafun":       (45,   55),

    # GPS
    "latitude":         (6,    38),    # India bounding box
    "longitude":        (68,   98),
    "altitude":         (-100, 4000),

    # Fault counter
    "faultnum":         (0,    9999),
}

# Binary (0/1) signal columns — any value outside {0,1} → NaN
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
    "xte_be_loco", "xangtrans",
]

# Max forward-fill duration for continuous sensors
MAX_FFILL_SECONDS = 30

# Fault categories for multi-class prediction model
FAULT_CATEGORIES = {
    "emergency_brake": [
        "air brake emergency",
        "vcd emergency",
        "emergency brake",
        "emg brake",
    ],
    "traction_fault": [
        "traction",
        "agt traction",
        "tractive",
        "tm isolation",
        "tm fault",
        "pec",
    ],
    "power_fault": [
        "vcb",
        "pantograph",
        "power",
        "transformer",
        "converter",
        "slg",
    ],
    "communication_fault": [
        "commu",
        "communication",
        "node",
        "dist commu",
    ],
    "other": [],   # catch-all
}
