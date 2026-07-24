"""
LocoIntel — Fault Category Mapping
=====================================
Maps raw errorinfo2 codes and FaultText patterns to
meaningful engineering fault categories.

Operational scope (v2)
-----------------------
Only 6 categories are trained and predicted. These are the faults that
STOP or SEVERELY IMPAIR a locomotive in service. Everything else is
mapped to "other" and excluded from model training.

Retained:
    emergency_brake   — VCD/vigilance trip, air brake loss → loco halts
    vcb_fault         — Vacuum circuit breaker trip → power cut
    pantograph_fault  — Panto pressure loss → power cut
    fire_alarm        — Fire/smoke detected → emergency stop
    earth_fault       — Earth fault → safety shutdown
    traction_fault    — Traction cutout → reduced/no power

Dropped from training (too ambiguous / low operational impact):
    braking_fault, cooling_fault, auxiliary_fault,
    communication_fault, speed_sensor_fault, battery_fault,
    compressor_fault, power_fault (subsumed into traction/vcb)
"""

# ── Fault Categories ──────────────────────────────────────────
FAULT_LABELS = [
    "normal",
    "emergency_brake",
    "pantograph_fault",
    "vcb_fault",
    "traction_fault",
    "fire_alarm",
    "earth_fault",
    "other",           # catch-all — excluded from model training
]

# Labels used for model training (excludes "normal" and "other")
TRAINING_FAULT_LABELS = [
    "emergency_brake",
    "pantograph_fault",
    "vcb_fault",
    "traction_fault",
    "fire_alarm",
    "earth_fault",
]

FAULT_DISPLAY = {
    "normal":           "✅ Normal",
    "emergency_brake":  "🛑 Emergency Brake",
    "pantograph_fault": "⚡ Pantograph Fault",
    "vcb_fault":        "🔌 VCB Fault",
    "traction_fault":   "⚙️ Traction Fault",
    "fire_alarm":       "🔥 Fire Alarm",
    "earth_fault":      "⚠️ Earth Fault",
    "other":            "— Other / Informational",
}

# ── errorinfo2 code → category ────────────────────────────────
# Only codes that map to the 6 retained categories are kept.
# All other codes will fall through to "other".
CODE_TO_CATEGORY = {
    # Pantograph
    239: "pantograph_fault", 255: "pantograph_fault", 256: "pantograph_fault",
    2:   "pantograph_fault", 24:  "pantograph_fault",

    # VCB (Vacuum Circuit Breaker)
    3:    "vcb_fault", 281:  "vcb_fault", 282:  "vcb_fault",
    295:  "vcb_fault", 342:  "vcb_fault", 347:  "vcb_fault",
    350:  "vcb_fault", 601:  "vcb_fault", 1951: "vcb_fault",

    # Emergency Brake
    19:   "emergency_brake", 20:   "emergency_brake", 36:   "emergency_brake",
    37:   "emergency_brake", 40:   "emergency_brake", 1166: "emergency_brake",
    2704: "emergency_brake", 2338: "emergency_brake", 1002: "emergency_brake",
    1001: "emergency_brake",

    # Traction
    499:  "traction_fault", 501:  "traction_fault", 521:  "traction_fault",
    93:   "traction_fault", 94:   "traction_fault", 95:   "traction_fault",
    2339: "traction_fault", 430:  "traction_fault", 49:   "traction_fault",
    2601: "traction_fault",   # traction motor blower

    # Earth Fault
    13:   "earth_fault", 2107: "earth_fault",
    2106: "earth_fault", 2713: "earth_fault",

    # Fire
    2599: "fire_alarm", 2101: "fire_alarm", 2102: "fire_alarm",
}

# ── Text keyword → category (fallback when code not mapped) ───
TEXT_KEYWORDS = [
    ("pantograph",      "pantograph_fault"),
    ("panto",           "pantograph_fault"),
    ("vcb",             "vcb_fault"),
    ("circuit breaker", "vcb_fault"),
    ("emergency brake", "emergency_brake"),
    ("emergency stop",  "emergency_brake"),
    ("vigilance",       "emergency_brake"),
    ("air brake",       "emergency_brake"),
    ("traction",        "traction_fault"),
    ("tractive",        "traction_fault"),
    ("earth fault",     "earth_fault"),
    ("earthfault",      "earth_fault"),
    ("fire",            "fire_alarm"),
    ("smoke",           "fire_alarm"),
]


def categorise_fault(errorinfo2=None, fault_text=None) -> str:
    """
    Map a fault record to a category string.

    Returns one of FAULT_LABELS. Anything not matching the 6 operational
    categories is returned as "other" — these rows are excluded from
    fault predictor training in train_fault_predictor.py.

    Parameters
    ----------
    errorinfo2 : int or str — fault code
    fault_text : str — fault description text (FaultText column)
    """
    # Try code mapping first
    if errorinfo2 is not None:
        try:
            code = int(float(str(errorinfo2)))
            cat  = CODE_TO_CATEGORY.get(code)
            if cat:
                return cat
        except (ValueError, TypeError):
            pass

    # Try text keyword matching
    if fault_text and str(fault_text).lower() not in ("nan", "none", ""):
        text_lower = str(fault_text).lower()
        for keyword, category in TEXT_KEYWORDS:
            if keyword in text_lower:
                return category

    return "other"


def is_training_fault(category: str) -> bool:
    """Return True if this category should be included in model training."""
    return category in TRAINING_FAULT_LABELS