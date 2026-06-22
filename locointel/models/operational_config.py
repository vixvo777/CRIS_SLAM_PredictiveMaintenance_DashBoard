"""
LocoIntel — Shared Operational Configuration
=============================================
Single source of truth for operational context rules used by BOTH
anomaly_store.py and prediction_store.py.

Philosophy
----------
A locomotive spends significant time stationary — parked at depots,
waiting at signals, or on maintenance hold (up to 10+ days observed).
During these periods, sensor readings are NOT representative of running
conditions and must NOT be flagged as anomalies or faults.

Observed halt statistics (from production data):
  - Median halt: ~16 minutes
  - 75th percentile: ~60 minutes
  - Max observed: 14,553 minutes (~10 days, depot hold)
  - 62% of all data rows are stationary (speed < 1 km/h)

Rules applied
-------------
1. STATIONARY suppression: any row where gpsspeed < STATIONARY_KMH
   is treated as non-operational. Sensor anomalies here are expected
   and not surfaced.

2. POST-HALT recovery: after a loco resumes movement, sensors need
   time to reach operating equilibrium. Anomalies within
   POST_HALT_RECOVERY_MIN of resuming movement are suppressed.
   Basis: thermal sensors lag ~15-20 min; brake pressure stabilises
   in ~5 min; we use 20 min as a conservative cover-all.

3. LONG HALT context: halts > LONG_HALT_MIN (60 min) trigger
   additional suppression of temperature and pressure sensors for
   POST_LONG_HALT_RECOVERY_MIN after resuming, because extended
   cooling/depressurisation takes longer to reverse.

4. SHORT BURST filter: anomaly bursts <= GLITCH_BURST_ROWS rows
   (~6 seconds at 2s sampling) with small reconstruction error are
   sensor glitches/transients, not real faults.

5. SEVERITY cap: stationary or recovering locos can NEVER be HIGH.
   Maximum severity during these periods is MEDIUM (and only if
   physics threshold is genuinely breached).

Sensors suppressed entirely (too noisy / not operationally actionable)
-----------------------------------------------------------------------
- nsc1_xafun, nsc2_xafun: AC frequency — fluctuates during pantograph
  switching and load changes; not a maintenance action item unless
  persistently out of range (not tracked here).

Sensors suppressed when stationary
-----------------------------------
- ltedemand, lbedemand: traction/braking demand — always near zero
  when parked; anomaly detection meaningless.
- mtrcctract1, mtrcctract2: motor contactors — open when parked; normal.
- gpsspeed: speed itself — zero when parked; not an anomaly.
- mprswemgbk: emergency brake — always active when parked; normal.
- mparkbkapp: park brake — always active when parked; normal.

Fault prediction assumptions
-----------------------------
- Pre-fault windows during STATIONARY or POST_HALT_RECOVERY periods
  are excluded from training and scoring, as sensor patterns do not
  reflect running fault precursors.
- Only 'other' and uncategorised faults that occur while stationary
  for > LONG_HALT_MIN are excluded from fault labels (they may be
  maintenance actions, not operational faults).
"""
import pandas as pd
# ── Speed threshold ───────────────────────────────────────────
STATIONARY_KMH = 1.0          # below this = not moving

# ── Post-halt recovery windows ────────────────────────────────
POST_HALT_RECOVERY_MIN      = 20   # suppress anomalies for 20 min after any halt ends
POST_LONG_HALT_RECOVERY_MIN = 45   # suppress temp/pressure for 45 min after long halt
LONG_HALT_MIN               = 60   # halts longer than this = "long halt"

# ── Glitch filter ─────────────────────────────────────────────
GLITCH_BURST_ROWS     = 3     # bursts <= this = transient glitch, ignore
SUSTAINED_BURST_ROWS  = 10    # bursts >= this = sustained, investigate
GLITCH_ERROR_OVERRIDE = 0.30  # even short bursts with error > this are surfaced

# ── Severity thresholds ───────────────────────────────────────
HIGH_RECON_ERROR   = 0.30
MEDIUM_RECON_ERROR = 0.10

# ── Fault categories that STOP or TERMINATE the loco ─────────
# HIGH severity is ONLY given to these. Everything else is MEDIUM or LOW.
# Basis: these faults either cut power, apply emergency brake, or trigger
# a safety shutdown — the loco cannot continue running.
LOCO_STOPPING_FAULT_CATEGORIES = frozenset({
    "emergency_brake",   # VCD/vigilance emergency brake — loco halts
    "vcb_fault",         # Vacuum circuit breaker trip — power cut
    "pantograph_fault",  # Sudden panto pressure loss — power cut
    "fire_alarm",        # Fire/smoke detected — emergency stop
    "earth_fault",       # Earth fault — safety shutdown
})

# Fault categories that impair but DON'T necessarily stop loco → max MEDIUM
LOCO_IMPAIRING_FAULT_CATEGORIES = frozenset({
    "traction_fault",    # Traction interlock — may continue at reduced power
    "braking_fault",     # Brake electronics issue — may continue with caution
    "power_fault",       # Primary voltage low — may continue briefly
    "compressor_fault",  # Compressor MCB open — affects brake reservoir refill
})

# Fault categories that are informational / don't stop loco → max LOW
LOCO_INFORMATIONAL_FAULT_CATEGORIES = frozenset({
    "communication_fault",  # Lifesign missing — controller comms issue
    "auxiliary_fault",      # Aux converter off — comfort systems affected
    "cooling_fault",        # Oil/coolant pressure — warning, monitor
    "speed_sensor_fault",   # CDS speed sensor — may trigger speed limiting
    "battery_fault",        # Battery voltage — monitor
    "other",
})

# ── Suppressed sensors (both anomaly + fault prediction) ──────
SUPPRESSED_SENSORS = frozenset({
    "nsc1_xafun",   # AC frequency — noisy, low operational impact
    "nsc2_xafun",   # AC frequency — same
})

# ── Stationary-only suppressed (meaningless when parked) ──────
STATIONARY_SUPPRESSED = frozenset({
    "ltedemand",    # traction demand — zero when parked
    "lbedemand",    # braking demand  — zero when parked
    "mtrcctract1",  # motor contactor — open when parked
    "mtrcctract2",  # motor contactor — open when parked
    "gpsspeed",     # speed itself
    "mprswemgbk",   # emergency brake — active when parked (normal)
    "mparkbkapp",   # park brake      — active when parked (normal)
})

# ── Sensors needing extra recovery time after long halt ───────
THERMAL_PRESSURE_SENSORS = frozenset({
    "xtempmotor1_2", "xtempmotor2_2", "xtempmotor3_2",
    "xatmp1oeltr_2", "xatmp2oeltr_2",
    "xadrucktr_2",   "xadrucksr_2",   "xprautobkln",
})

# ── Physics thresholds (used by both anomaly + prediction) ────
SENSOR_THRESHOLDS = {
    "xtempmotor1_2":  {"warn": 70,  "crit": 100, "inv": False, "unit": "°C",   "desc": "Motor 1 winding temp (traction motor)"},
    "xtempmotor2_2":  {"warn": 70,  "crit": 100, "inv": False, "unit": "°C",   "desc": "Motor 2 winding temp (traction motor)"},
    "xtempmotor3_2":  {"warn": 70,  "crit": 100, "inv": False, "unit": "°C",   "desc": "Motor 3 winding temp (traction motor)"},
    "xatmp1oeltr_2":  {"warn": 60,  "crit": 90,  "inv": False, "unit": "°C",   "desc": "Traction transformer 1 oil temp"},
    "xatmp2oeltr_2":  {"warn": 60,  "crit": 90,  "inv": False, "unit": "°C",   "desc": "Traction transformer 2 oil temp"},
    "xu_battery":     {"warn": 102, "crit": 95,  "inv": True,  "unit": "V",    "desc": "Battery voltage (105-120V nominal)"},
    "xuprim_1":       {"warn": 260, "crit": 300, "inv": False, "unit": "V",    "desc": "Primary pantograph voltage"},
    "xiprim_1":       {"warn": 35,  "crit": 45,  "inv": False, "unit": "A",    "desc": "Primary current draw"},
    "xadrucktr_2":    {"warn": 3.5, "crit": 2.0, "inv": True,  "unit": "bar",  "desc": "Trainline brake pressure (4-8 bar nominal)"},
    "xadrucksr_2":    {"warn": 3.5, "crit": 2.0, "inv": True,  "unit": "bar",  "desc": "Service reservoir pressure"},
    "xprautobkln":    {"warn": 3.5, "crit": 2.0, "inv": True,  "unit": "bar",  "desc": "Auto brake line pressure"},
    "ltedemand":      {"warn": 90,  "crit": 98,  "inv": False, "unit": "%",    "desc": "Traction demand % (motion only)"},
    "gpsspeed":       {"warn": 120, "crit": 140, "inv": False, "unit": "km/h", "desc": "GPS speed"},
}


def classify_row(speed: float, minutes_since_halt_end: float,
                 halt_duration_min: float) -> dict:
    """
    Classify the operational context of a single data row.

    Parameters
    ----------
    speed                : gpsspeed value (km/h)
    minutes_since_halt_end : minutes since loco last resumed movement
                             (0 if currently moving without recent halt,
                              999 if loco is currently stationary)
    halt_duration_min    : duration of the most recent halt (minutes)

    Returns
    -------
    dict with keys:
      moving           : bool
      in_recovery      : bool  (post-halt recovery window)
      long_halt        : bool  (most recent halt was > LONG_HALT_MIN)
      suppress_all     : bool  (suppress ALL anomalies for this row)
      suppress_thermal : bool  (suppress thermal/pressure specifically)
      max_severity     : str   (maximum allowed severity: HIGH/MEDIUM/LOW)
    """
    moving        = speed >= STATIONARY_KMH
    long_halt     = halt_duration_min >= LONG_HALT_MIN
    in_recovery   = (
        moving and
        minutes_since_halt_end < (
            POST_LONG_HALT_RECOVERY_MIN if long_halt else POST_HALT_RECOVERY_MIN
        )
    )
    suppress_all     = not moving
    suppress_thermal = in_recovery and long_halt
    max_severity     = "HIGH" if (moving and not in_recovery) else (
                       "MEDIUM" if moving else "LOW"
                   )

    return {
        "moving":           moving,
        "in_recovery":      in_recovery,
        "long_halt":        long_halt,
        "suppress_all":     suppress_all,
        "suppress_thermal": suppress_thermal,
        "max_severity":     max_severity,
    }


def add_operational_context(df: pd.DataFrame,
                             speed_col: str = "gpsspeed",
                             time_col:  str = "devicetime") -> pd.DataFrame:
    """
    Add operational context columns to a scored DataFrame.
    Safe to call even if speed_col or time_col are missing.
    """
    df = df.copy()

    # If speed column missing, assume always moving (conservative)
    if speed_col not in df.columns:
        df["_moving"]             = True
        df["_halt_duration_min"]  = 0.0
        df["_min_since_halt_end"] = 999.0
        df["_in_recovery"]        = False
        df["_long_halt"]          = False
        df["_suppress_all"]       = False
        df["_suppress_thermal"]   = False
        df["_max_severity"]       = "HIGH"
        return df

    df[time_col] = pd.to_datetime(df[time_col], errors="coerce")

    results = []
    for locoid, grp in df.groupby("locoid", sort=False):
        grp   = grp.sort_values(time_col).copy()
        speed = grp[speed_col].fillna(0).astype(float)

        moving   = speed >= STATIONARY_KMH
        halt_grp = (moving != moving.shift()).cumsum()

        halt_dur  = pd.Series(0.0, index=grp.index)
        min_since = pd.Series(999.0, index=grp.index)

        # Compute duration of each halt segment
        for _, hgrp in grp.groupby(halt_grp):
            is_halt = not (speed.loc[hgrp.index] >= STATIONARY_KMH).all()
            if is_halt:
                times = grp.loc[hgrp.index, time_col]
                dur   = (times.max() - times.min()).total_seconds() / 60
                halt_dur.loc[hgrp.index] = dur

        # Forward pass: compute minutes since last halt ended
        last_halt_dur   = 0.0
        last_halt_end_t = None

        for idx in grp.index:
            t  = grp.loc[idx, time_col]
            mv = speed.loc[idx] >= STATIONARY_KMH

            if not mv:
                last_halt_dur   = halt_dur.loc[idx]
                last_halt_end_t = t
                min_since.loc[idx] = 999.0
            else:
                if last_halt_end_t is not None and pd.notna(last_halt_end_t):
                    elapsed = (t - last_halt_end_t).total_seconds() / 60
                    min_since.loc[idx] = elapsed
                else:
                    min_since.loc[idx] = 999.0

        grp["_moving"]             = moving
        grp["_halt_duration_min"]  = halt_dur
        grp["_min_since_halt_end"] = min_since

        # Classify each row
        def _classify(r):
            mv       = bool(r["_moving"])
            halt_d   = float(r["_halt_duration_min"])
            since    = float(r["_min_since_halt_end"])
            long_h   = halt_d >= LONG_HALT_MIN
            rec_win  = POST_LONG_HALT_RECOVERY_MIN if long_h else POST_HALT_RECOVERY_MIN
            in_rec   = mv and since < rec_win
            supp_all = not mv
            supp_th  = in_rec and long_h
            if mv and not in_rec:
                max_sev = "HIGH"
            elif mv:
                max_sev = "MEDIUM"
            else:
                max_sev = "LOW"
            return pd.Series({
                "_in_recovery":      in_rec,
                "_long_halt":        long_h,
                "_suppress_all":     supp_all,
                "_suppress_thermal": supp_th,
                "_max_severity":     max_sev,
            })

        ctx = grp.apply(_classify, axis=1)
        for col in ctx.columns:
            grp[col] = ctx[col]

        results.append(grp)

    return pd.concat(results, ignore_index=False).sort_index()


def _safe_speed(row, col):
    try:
        v = float(row[col])
        return 0.0 if v != v else v
    except Exception:
        return 0.0