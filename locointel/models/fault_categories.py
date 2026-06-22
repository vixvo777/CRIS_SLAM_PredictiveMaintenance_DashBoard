"""
LocoIntel — Fault Category Mapping
=====================================
Maps raw errorinfo2 codes and FaultText patterns to
meaningful engineering fault categories.
"""

# ── Fault Categories ──────────────────────────────────────────
FAULT_LABELS = [
    "normal",
    "emergency_brake",
    "pantograph_fault",
    "vcb_fault",
    "traction_fault",
    "power_fault",
    "communication_fault",
    "braking_fault",
    "cooling_fault",
    "auxiliary_fault",
    "speed_sensor_fault",
    "earth_fault",
    "compressor_fault",
    "battery_fault",
    "fire_alarm",
    "other",
]

FAULT_DISPLAY = {
    "normal":               "✅ Normal",
    "emergency_brake":      "🛑 Emergency Brake",
    "pantograph_fault":     "⚡ Pantograph Fault",
    "vcb_fault":            "🔌 VCB Fault",
    "traction_fault":       "⚙️ Traction Fault",
    "power_fault":          "⚡ Power Fault",
    "communication_fault":  "📡 Comm Fault",
    "braking_fault":        "🛑 Braking Fault",
    "cooling_fault":        "🌡️ Cooling Fault",
    "auxiliary_fault":      "🔧 Auxiliary Fault",
    "speed_sensor_fault":   "📍 Speed Sensor",
    "earth_fault":          "⚠️ Earth Fault",
    "compressor_fault":     "💨 Compressor Fault",
    "battery_fault":        "🔋 Battery Fault",
    "fire_alarm":           "🔥 Fire Alarm",
    "other":                "⚠️ Other",
}

# ── errorinfo2 code → category ────────────────────────────────
CODE_TO_CATEGORY = {
    # Pantograph
    239: "pantograph_fault", 255: "pantograph_fault", 256: "pantograph_fault",
    2: "pantograph_fault",   24: "pantograph_fault",

    # VCB (Vacuum Circuit Breaker)
    3: "vcb_fault",    281: "vcb_fault",   282: "vcb_fault",
    295: "vcb_fault",  342: "vcb_fault",   347: "vcb_fault",
    350: "vcb_fault",  601: "vcb_fault",   1951: "vcb_fault",

    # Emergency Brake
    19: "emergency_brake",   20: "emergency_brake",  36: "emergency_brake",
    37: "emergency_brake",   40: "emergency_brake",  1166: "emergency_brake",
    2704: "emergency_brake", 2338: "emergency_brake", 1002: "emergency_brake",
    1001: "emergency_brake",

    # Traction
    499: "traction_fault",  501: "traction_fault",  521: "traction_fault",
    93: "traction_fault",   94: "traction_fault",   95: "traction_fault",
    2339: "traction_fault", 430: "traction_fault",  49: "traction_fault",

    # Power / Voltage
    20: "power_fault",   41: "power_fault",   1275: "power_fault",
    96: "power_fault",   85: "power_fault",   87: "power_fault",
    66: "power_fault",   2802: "power_fault",

    # Communication / Lifesign
    1: "communication_fault",   4: "communication_fault",
    14: "communication_fault",  34: "communication_fault",
    111: "communication_fault", 2104: "communication_fault",

    # Braking
    1162: "braking_fault", 1161: "braking_fault", 1004: "braking_fault",
    1584: "braking_fault", 22: "braking_fault",   2722: "braking_fault",

    # Cooling / Thermal
    15: "cooling_fault",   18: "cooling_fault",   538: "cooling_fault",
    540: "cooling_fault",  1947: "cooling_fault", 1948: "cooling_fault",
    2610: "cooling_fault", 2611: "cooling_fault", 2612: "cooling_fault",
    2613: "cooling_fault", 2614: "cooling_fault", 2615: "cooling_fault",

    # Auxiliary
    571: "auxiliary_fault", 572: "auxiliary_fault", 582: "auxiliary_fault",
    98: "auxiliary_fault",  99: "auxiliary_fault",  100: "auxiliary_fault",
    563: "auxiliary_fault", 566: "auxiliary_fault",

    # Speed Sensor
    951: "speed_sensor_fault", 952: "speed_sensor_fault",
    953: "speed_sensor_fault", 954: "speed_sensor_fault",
    955: "speed_sensor_fault", 956: "speed_sensor_fault",

    # Earth Fault
    13: "earth_fault",   2107: "earth_fault",
    2106: "earth_fault", 2713: "earth_fault",

    # Compressor
    5: "compressor_fault",    8: "compressor_fault",
    2608: "compressor_fault", 2609: "compressor_fault",

    # Battery
    12: "battery_fault",  910: "battery_fault",
    491200: "battery_fault", 491201: "battery_fault",

    # Fire
    2599: "fire_alarm", 2101: "fire_alarm", 2102: "fire_alarm",

    # Traction motor blower
    2601: "traction_fault",
}

# ── Text keyword → category (fallback when code not mapped) ───
TEXT_KEYWORDS = [
    ("pantograph", "pantograph_fault"),
    ("panto",      "pantograph_fault"),
    ("vcb",        "vcb_fault"),
    ("circuit breaker", "vcb_fault"),
    ("emergency brake", "emergency_brake"),
    ("emergency stop",  "emergency_brake"),
    ("vigilance",       "emergency_brake"),
    ("brake cock",      "braking_fault"),
    ("brake pipe",      "braking_fault"),
    ("brake electron",  "braking_fault"),
    ("air brake",       "emergency_brake"),
    ("traction",        "traction_fault"),
    ("tractive",        "traction_fault"),
    ("catenary",        "power_fault"),
    ("voltage",         "power_fault"),
    ("primary voltage", "power_fault"),
    ("lifesign",        "communication_fault"),
    ("trainbus",        "communication_fault"),
    ("subsystem",       "communication_fault"),
    ("cooling",         "cooling_fault"),
    ("coolant",         "cooling_fault"),
    ("oil circuit",     "cooling_fault"),
    ("oil pressure",    "cooling_fault"),
    ("transformer",     "cooling_fault"),
    ("water",           "cooling_fault"),
    ("auxiliary",       "auxiliary_fault"),
    ("aux",             "auxiliary_fault"),
    ("filter",          "auxiliary_fault"),
    ("speed sensor",    "speed_sensor_fault"),
    ("speed disturb",   "speed_sensor_fault"),
    ("earth fault",     "earth_fault"),
    ("earthfault",      "earth_fault"),
    ("compressor",      "compressor_fault"),
    ("battery",         "battery_fault"),
    ("battery charger", "battery_fault"),
    ("fire",            "fire_alarm"),
    ("smoke",           "fire_alarm"),
]


def categorise_fault(errorinfo2=None, fault_text=None) -> str:
    """
    Map a fault record to a category string.

    Parameters
    ----------
    errorinfo2 : int or str — fault code
    fault_text : str — fault description text

    Returns
    -------
    str — one of FAULT_LABELS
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
