# ============================================================
#  LocoIntel — tests/test_pipeline.py
#  Full test suite for Phase 1 pipeline.
#  Run: cd locointel && python -m pytest tests/test_pipeline.py -v
# ============================================================

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
import pandas as pd
import numpy as np

FULL_SIGNAL_CSV = "31604_signal.csv"
FULL_FAULT_CSV  = "31604_fault.csv"

FAULT_COLUMNS = [
    "LFDId", "locoid", "latitude", "longitude", "errorinfo2", 
    "processorid", "faulttime", "FaultText", "LFDSlamRecordDate", "Vendor"
]

SIGNAL_COLUMNS = [
    "latitude", "longitude", "altitude", "gpsspeed", "devicetime", "mcab2active", "mcab1active", 
    "mprswpan1", "mprswpan2", "mvcb_on", "mprswbkcyl1", "mprswbkcyl2", "mparkbkapp", "lconstspeed", 
    "ltrvdirfor", "ltrvdirrev", "mprswemgbk", "bcontcompr1", "bcontcompr2", "mmcbbloct1", "mmcbbloct2", 
    "mmcbpumpc1", "mmcbpumpc2", "mmcbpumpt1", "mmcbpumpt2", "mmcbblotm1", "mmcbblotm2", "mmcbblomr1", 
    "mmcbblomr2", "mmcbmscblo1", "mmcbmscblo2", "mmcbtscblo1", "mmcbtscblo2", "bstb1_off", "bstb2_off", 
    "bhbb1_off", "bhbb2_off", "bbda1_off", "bbda2_off", "bslg1_off", "bslg2_off", "bbur1_off", "bbur2_off", 
    "bbur3_off", "bflg1_off", "bflg2_off", "ltedemand", "lbedemand", "lt_bdem_2_3", "lt_bdem_1_3", 
    "mldsein_1", "mldsein_2", "msrsein_1", "msrsein_2", "bresvigpebk", "bvigreset", "bvigcontrol", 
    "mvigwarn", "mprsw8bar", "mprswlowmr", "bsubs01_off", "bsubs02_off", "bsubs03_off", "bsubs04_off", 
    "bsubs05_off", "bsubs06_off", "bsubs07_off", "bsubs08_off", "bsubs09_off", "bsubs010_off", 
    "bsubs011_off", "bsubs012_off", "bsubs013_off", "bsubs014_off", "bsubs015_off", "bsubs016_off", 
    "bsubs017_off", "bsubs018_off", "bsubs019_off", "mventlevel1_bur1", "mventlevel2_bur1", 
    "mventlevel3_bur1", "mventlevel1_bur2", "mventlevel2_bur2", "mventlevel3_bur2", "xu_battery", 
    "xte_be_loco", "xspeedloco", "xangtrans", "xuprim_1", "xiprim_1", "xaifilts_1", "xaifilts_2", 
    "xpn_1", "xpn_2", "nsc1_xafun", "nsc2_xafun", "xadrucktr_1", "xadrucktr_2", "xnodemsc_1", 
    "xnodemsc_2", "xadrucksr_1", "xadrucksr_2", "xvist_a1_1", "xvist_a2_1", "xvist_a3_1", "xvist_a1_2", 
    "xvist_a2_2", "xvist_a3_2", "xprautobkln", "xenergkwh_plus", "xenergkwh_minus", "xpressurecv_1", 
    "xpressurecv_2", "asc1_xaud", "asc2_xaud", "wte_be_loco", "xatmp1oeltr_1", "xatmp1oeltr_2", 
    "xatmp2oeltr_1", "xatmp2oeltr_2", "xtempmotor1_1", "xtempmotor2_1", "xtempmotor3_1", 
    "xtempmotor1_2", "xtempmotor2_2", "xtempmotor3_2", "xatmp1oelsr_1", "xatmp1oelsr_2", 
    "xatmp2oelsr_1", "xatmp2oelsr_2", "swversionflg1", "swversionflg2", "swversionslg1", 
    "swversionslg2", "swversionstb1", "swversionstb2", "swversionhbb1", "swversionhbb2", 
    "xuun_bur1", "xuun_bur2", "xuun_bur3", "xuuz1_bur1", "xuuz1_bur2", "xuuz1_bur3", "xuiz1_bur1", 
    "xuiz1_bur2", "xuiz1_bur3", "nsc1_xauneff", "nsc2_xauneff", "odometerK", "odometerM", 
    "odometerG", "xenergymwh_ec", "xenergygwh_ec", "xenergymwh_er", "xenergyfwh_er", "faultnum", 
    "xnode_slg1", "xnode_slg2", "mtrcctract1", "mtrcctract2", "xaibur", "nsc1_xaud", "nsc2_xaud", 
    "bur_1_xufwr", "bur_2_xufwr", "bur_3_xufwr", "LPSSlamRecordDate", "Vendor", "locoid", "LPSDId"
]
# ── Shared fixtures (session-scoped for speed) ───────────────

    
@pytest.fixture(scope="session")
def raw_signal():
    return pd.read_csv(FULL_SIGNAL_CSV,nrows=10_000, low_memory=False)

@pytest.fixture(scope="session")
def raw_fault():
    return pd.read_csv(FULL_FAULT_CSV, low_memory=False)

@pytest.fixture(scope="session")
def clean_signal(raw_signal):
    from etl.cleaning import clean_signal_data
    return clean_signal_data(raw_signal.copy())
 
@pytest.fixture(scope="session")
def clean_fault(raw_fault, clean_signal):
    from etl.cleaning import clean_fault_data
    return clean_fault_data(raw_fault.copy(), signal_df=clean_signal)

@pytest.fixture(scope="session")
def merged(clean_signal, clean_fault):
    from etl.fault_labeling import merge_fault_signal
    return merge_fault_signal(clean_signal.copy(), clean_fault.copy())

@pytest.fixture(scope="session")
def labeled(merged, clean_fault):
    from etl.fault_labeling import create_labeled_windows
    return create_labeled_windows(merged.copy(), clean_fault.copy())

@pytest.fixture(scope="class")
def features(labeled):
    from etl.feature_engineering import engineer_features
    return engineer_features(labeled.head(3000).copy())


# ══════════════════════════════════════════════════════════════
#  INGESTION
# ══════════════════════════════════════════════════════════════

class TestIngestion:
    def test_signal_loads(self, raw_signal):
        assert len(raw_signal) > 0
        assert "locoid" in raw_signal.columns

    def test_signal_has_enough_columns(self, raw_signal):
        assert len(raw_signal.columns) >= 160, \
            f"Expected ≥160 cols, got {len(raw_signal.columns)}"

    def test_fault_loads(self, raw_fault):
        assert len(raw_fault) > 0
        assert "FaultText" in raw_fault.columns
        assert "locoid"    in raw_fault.columns

    def test_signal_has_timestamp_col(self, raw_signal):
        from config.settings import SIGNAL_DATE_COL
        assert SIGNAL_DATE_COL in raw_signal.columns or "devicetime" in raw_signal.columns

    def test_fault_has_timestamp_col(self, raw_fault):
        from config.settings import FAULT_DATE_COL
        assert FAULT_DATE_COL in raw_fault.columns


# ══════════════════════════════════════════════════════════════
#  SIGNAL CLEANING
# ══════════════════════════════════════════════════════════════

class TestSignalCleaning:

    def test_output_is_dataframe(self, clean_signal):
        assert isinstance(clean_signal, pd.DataFrame)
        assert len(clean_signal) > 0

    def test_locoid_col_exists(self, clean_signal):
        assert "locoid" in clean_signal.columns, \
            f"locoid missing! Columns: {list(clean_signal.columns[:10])}"

    def test_devicetime_col_exists(self, clean_signal):
        assert "devicetime" in clean_signal.columns, \
            "devicetime column missing after cleaning"

    def test_timestamps_are_datetime(self, clean_signal):
        assert pd.api.types.is_datetime64_any_dtype(clean_signal["devicetime"]), \
            f"devicetime should be datetime64, got {clean_signal['devicetime'].dtype}"

    def test_no_null_timestamps(self, clean_signal):
        nulls = clean_signal["devicetime"].isnull().sum()
        assert nulls == 0, f"{nulls} null timestamps after cleaning"

    def test_locoid_is_string(self, clean_signal):
        # Accept both object and StringDtype (pandas 2.x uses StringDtype for str cols)
        dtype_str = str(clean_signal["locoid"].dtype)
        assert "str" in dtype_str or "object" in dtype_str, \
            f"locoid should be string dtype, got {dtype_str}"

    def test_sorted_by_loco_time(self, clean_signal):
        for loco, grp in clean_signal.groupby("locoid"):
            times = grp["devicetime"].values
            assert (times[:-1] <= times[1:]).all(), \
                f"Loco {loco} not sorted by time"

    def test_no_exact_duplicates(self, clean_signal):
        dupes = clean_signal.duplicated(subset=["locoid", "devicetime"]).sum()
        assert dupes == 0, f"{dupes} duplicate (locoid, devicetime) rows"

    def test_battery_voltage_in_range(self, clean_signal):
        if "xu_battery" not in clean_signal.columns:
            pytest.skip("xu_battery not in data")
        valid = clean_signal["xu_battery"].dropna()
        assert float(valid.min()) >= 80,  f"Battery min too low: {valid.min()}"
        assert float(valid.max()) <= 135, f"Battery max too high: {valid.max()}"

    def test_speed_non_negative(self, clean_signal):
        if "gpsspeed" not in clean_signal.columns:
            pytest.skip("gpsspeed not in data")
        valid = clean_signal["gpsspeed"].dropna().astype(float)
        assert (valid < 0).sum() == 0, "Negative speed values found"
        assert float(valid.max()) <= 160, f"Speed too high: {valid.max()}"

    def test_motor_temp_range(self, clean_signal):
        for col in ["xtempmotor1_2", "xtempmotor2_2", "xtempmotor3_2"]:
            if col not in clean_signal.columns:
                continue
            valid = clean_signal[col].dropna().astype(float)
            assert float(valid.max()) <= 150, f"{col} max too high: {valid.max()}"

    def test_binary_cols_are_01(self, clean_signal):
        from config.settings import BINARY_SIGNAL_COLS
        for col in BINARY_SIGNAL_COLS:
            if col not in clean_signal.columns:
                continue
            unique = set(clean_signal[col].dropna().unique())
            assert unique.issubset({0, 1, 0.0, 1.0}), \
                f"Binary col {col} has non-0/1 values: {unique}"

    def test_no_sentinel_values(self, clean_signal):
        # -999 and -9999 are always invalid sentinels
        # 9999 is excluded because some counters (e.g. xnode_slg2) legitimately reach it
        numeric = clean_signal.select_dtypes(include=[np.number])
        for sentinel in [-999, -9999]:
            count = int((numeric == sentinel).sum().sum())
            assert count == 0, f"Sentinel value {sentinel} still present: {count} occurrences"


# ══════════════════════════════════════════════════════════════
#  FAULT CLEANING
# ══════════════════════════════════════════════════════════════

class TestFaultCleaning:

    def test_output_is_dataframe(self, clean_fault):
        assert isinstance(clean_fault, pd.DataFrame)
        assert len(clean_fault) > 0

    def test_fault_datetime_exists(self, clean_fault):
        assert "fault_datetime" in clean_fault.columns

    def test_fault_datetime_is_datetime(self, clean_fault):
        assert pd.api.types.is_datetime64_any_dtype(clean_fault["fault_datetime"]), \
            f"fault_datetime should be datetime64, got {clean_fault['fault_datetime'].dtype}"

    def test_no_null_fault_datetime(self, clean_fault):
        nulls = clean_fault["fault_datetime"].isnull().sum()
        assert nulls == 0, f"{nulls} null fault_datetime values"

    def test_no_null_fault_text(self, clean_fault):
        assert clean_fault["FaultText"].isnull().sum() == 0

    def test_fault_categories_valid(self, clean_fault):
        assert "fault_category" in clean_fault.columns
        valid = {"emergency_brake","traction_fault","power_fault","communication_fault","other"}
        unknown = set(clean_fault["fault_category"].unique()) - valid
        assert not unknown, f"Unknown fault categories: {unknown}"

    def test_no_duplicate_faults(self, clean_fault):
        dupes = clean_fault.duplicated(subset=["locoid","fault_datetime","FaultText"]).sum()
        assert dupes == 0, f"{dupes} duplicate fault records"

    def test_locoid_is_string(self, clean_fault):
        dtype_str = str(clean_fault["locoid"].dtype)
        assert "str" in dtype_str or "object" in dtype_str, \
            f"locoid should be string dtype, got {dtype_str}"


# ══════════════════════════════════════════════════════════════
#  FAULT ↔ SIGNAL MERGE
# ══════════════════════════════════════════════════════════════

class TestMerge:

    def test_merged_has_fault_columns(self, merged):
        for col in ["matched_fault_id","matched_fault_text",
                    "matched_fault_category","fault_match_delta_sec"]:
            assert col in merged.columns, f"Missing merge column: {col}"

    def test_locoid_preserved_in_merge(self, merged):
        assert "locoid" in merged.columns

    def test_devicetime_preserved_in_merge(self, merged):
        assert "devicetime" in merged.columns

    def test_match_delta_within_tolerance(self, merged):
        from config.settings import FAULT_MATCH_TOLERANCE_SEC
        matched = merged["fault_match_delta_sec"].dropna()
        if len(matched) == 0:
            pytest.skip("No fault matches found")
        assert float(matched.max()) <= FAULT_MATCH_TOLERANCE_SEC, \
            f"Match delta {matched.max():.1f}s exceeds tolerance {FAULT_MATCH_TOLERANCE_SEC}s"

    def test_match_rate_reasonable(self, merged, clean_fault):
        matched     = merged["matched_fault_id"].notna().sum()
        total       = len(clean_fault)
        match_rate  = matched / max(1, total)
        assert match_rate > 0.05, \
            f"Match rate too low: {match_rate:.1%} — check timestamp alignment"


# ══════════════════════════════════════════════════════════════
#  LABELING
# ══════════════════════════════════════════════════════════════

class TestLabeling:

    def test_label_col_exists(self, labeled):
        assert "label" in labeled.columns

    def test_label_values_valid(self, labeled):
        valid = {"normal","emergency_brake","traction_fault",
                 "power_fault","communication_fault","other"}
        unknown = set(labeled["label"].unique()) - valid
        assert not unknown, f"Invalid labels: {unknown}"

    def test_normal_class_exists(self, labeled):
        assert (labeled["label"] == "normal").sum() > 0

    def test_fault_class_exists(self, labeled):
        assert (labeled["label"] != "normal").sum() > 0, "No fault-labeled rows found"

    def test_minutes_to_fault_mostly_positive(self, labeled):
        fault_rows = labeled[labeled["label"] != "normal"]
        if len(fault_rows) == 0:
            pytest.skip("No fault rows to check")
        valid_mtf = fault_rows["minutes_to_fault"].dropna()
        pct_ok = (valid_mtf >= -5).mean()
        assert pct_ok >= 0.90, f"Too many negative minutes_to_fault: only {pct_ok:.1%} ok"

    def test_locoid_in_labeled(self, labeled):
        assert "locoid" in labeled.columns


# ══════════════════════════════════════════════════════════════
#  FEATURE ENGINEERING
# ══════════════════════════════════════════════════════════════

class TestFeatureEngineering:

    def test_rolling_features_created(self, features):
        roll_cols = [c for c in features.columns if "_roll" in c]
        assert len(roll_cols) >= 10, f"Too few rolling features: {len(roll_cols)}"

    def test_health_scores_in_range(self, features):
        for col in ["health_score","health_thermal","health_electrical",
                    "health_braking","health_traction"]:
            if col not in features.columns:
                continue
            valid = features[col].dropna()
            assert float(valid.min()) >= 0   and float(valid.max()) <= 100, \
                f"{col} out of 0-100: [{valid.min():.1f}, {valid.max():.1f}]"

    def test_temporal_features_exist(self, features):
        for col in ["hour_of_day","day_of_week","hour_sin","hour_cos"]:
            assert col in features.columns, f"Missing temporal feature: {col}"

    def test_delta_features_exist(self, features):
        delta_cols = [c for c in features.columns if "_delta1" in c]
        assert len(delta_cols) >= 3, f"Too few delta features: {len(delta_cols)}"

    def test_no_inf_values(self, features):
        numeric = features.select_dtypes(include=[np.number])
        inf_count = np.isinf(numeric.values).sum()
        assert inf_count == 0, f"{inf_count} infinite values in features"

    def test_locoid_in_features(self, features):
        assert "locoid" in features.columns

    def test_devicetime_in_features(self, features):
        assert "devicetime" in features.columns


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])