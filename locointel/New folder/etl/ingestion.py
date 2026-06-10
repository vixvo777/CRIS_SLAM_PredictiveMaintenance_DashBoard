# ============================================================
#  LocoIntel — etl/ingestion.py
#  Load raw signal + fault data from CSV files.
#  
# ============================================================

import pandas as pd
import logging
from pathlib import Path
from typing import Optional, Union

logger = logging.getLogger(__name__)

# ── Column schemas ───────────────────────────────────────────
SIGNAL_COLS = [
    "latitude", "longitude", "altitude", "gpsspeed", "devicetime",
    "mcab2active", "mcab1active", "mprswpan1", "mprswpan2", "mvcb_on",
    "mprswbkcyl1", "mprswbkcyl2", "mparkbkapp", "lconstspeed",
    "ltrvdirfor", "ltrvdirrev", "mprswemgbk", "bcontcompr1", "bcontcompr2",
    "mmcbbloct1", "mmcbbloct2", "mmcbpumpc1", "mmcbpumpc2", "mmcbpumpt1",
    "mmcbpumpt2", "mmcbblotm1", "mmcbblotm2", "mmcbblomr1", "mmcbblomr2",
    "mmcbmscblo1", "mmcbmscblo2", "mmcbtscblo1", "mmcbtscblo2",
    "bstb1_off", "bstb2_off", "bhbb1_off", "bhbb2_off", "bbda1_off",
    "bbda2_off", "bslg1_off", "bslg2_off", "bbur1_off", "bbur2_off",
    "bbur3_off", "bflg1_off", "bflg2_off", "ltedemand", "lbedemand",
    "lt_bdem_2_3", "lt_bdem_1_3", "mldsein_1", "mldsein_2", "msrsein_1",
    "msrsein_2", "bresvigpebk", "bvigreset", "bvigcontrol", "mvigwarn",
    "mprsw8bar", "mprswlowmr", "bsubs01_off", "bsubs02_off", "bsubs03_off",
    "bsubs04_off", "bsubs05_off", "bsubs06_off", "bsubs07_off", "bsubs08_off",
    "bsubs09_off", "bsubs010_off", "bsubs011_off", "bsubs012_off",
    "bsubs013_off", "bsubs014_off", "bsubs015_off", "bsubs016_off",
    "bsubs017_off", "bsubs018_off", "bsubs019_off",
    "mventlevel1_bur1", "mventlevel2_bur1", "mventlevel3_bur1",
    "mventlevel1_bur2", "mventlevel2_bur2", "mventlevel3_bur2",
    "xu_battery", "xte_be_loco", "xspeedloco", "xangtrans",
    "xuprim_1", "xiprim_1", "xaifilts_1", "xaifilts_2", "xpn_1", "xpn_2",
    "nsc1_xafun", "nsc2_xafun", "xadrucktr_1", "xadrucktr_2",
    "xnodemsc_1", "xnodemsc_2", "xadrucksr_1", "xadrucksr_2",
    "xvist_a1_1", "xvist_a2_1", "xvist_a3_1", "xvist_a1_2", "xvist_a2_2", "xvist_a3_2",
    "xprautobkln", "xenergkwh_plus", "xenergkwh_minus",
    "xpressurecv_1", "xpressurecv_2", "asc1_xaud", "asc2_xaud", "wte_be_loco",
    "xatmp1oeltr_1", "xatmp1oeltr_2", "xatmp2oeltr_1", "xatmp2oeltr_2",
    "xtempmotor1_1", "xtempmotor2_1", "xtempmotor3_1",
    "xtempmotor1_2", "xtempmotor2_2", "xtempmotor3_2",
    "xatmp1oelsr_1", "xatmp1oelsr_2", "xatmp2oelsr_1", "xatmp2oelsr_2",
    "swversionflg1", "swversionflg2", "swversionslg1", "swversionslg2",
    "swversionstb1", "swversionstb2", "swversionhbb1", "swversionhbb2",
    "xuun_bur1", "xuun_bur2", "xuun_bur3",
    "xuuz1_bur1", "xuuz1_bur2", "xuuz1_bur3",
    "xuiz1_bur1", "xuiz1_bur2", "xuiz1_bur3",
    "nsc1_xauneff", "nsc2_xauneff",
    "odometerK", "odometerM", "odometerG",
    "xenergymwh_ec", "xenergygwh_ec", "xenergymwh_er", "xenergyfwh_er",
    "faultnum", "xnode_slg1", "xnode_slg2", "mtrcctract1", "mtrcctract2",
    "xaibur", "nsc1_xaud", "nsc2_xaud",
    "bur_1_xufwr", "bur_2_xufwr", "bur_3_xufwr",
    "LPSSlamRecordDate", "Vendor", "locoid", "LPSDId",
]

FAULT_COLS = [
    "LFDId", "locoid", "latitude", "longitude",
    "errorinfo2", "processorid", "faulttime",
    "FaultText", "LFDSlamRecordDate", "Vendor",
]



# ── Kept for backwards-compat with pipeline.py ──────────────
def load_from_csv(signal_file: str, fault_file: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    logger.info(f"Loading {signal_file} and {fault_file}...")
    
    # Changed header=0 to header=None to prevent data loss
    sig = pd.read_csv(signal_file, names=SIGNAL_COLS, header=None)
    flt = pd.read_csv(fault_file, names=FAULT_COLS, header=None)
    
    return sig, flt