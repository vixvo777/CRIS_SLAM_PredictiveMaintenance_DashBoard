# ============================================================
#  LocoIntel — tests/test_pipeline.py
#  Validates every Phase 1 step against the actual CSV data.
#  Run: python -m pytest tests/test_pipeline.py -v
# ============================================================

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
import pandas as pd
import numpy as np

# ── Paths to sample data ─────────────────────────────────────
SIGNAL_CSV = "tests/sample_signal.csv"   # 5000-row sample
FAULT_CSV  = "tests/sample_fault.csv"

# We'll use the full CSVs for integration tests if available
FULL_SIGNAL_CSV = "/mnt/user-data/uploads/Loco_process_signals_25092025_05102025.csv"
FULL_FAULT_CSV  = "/mnt/user-data/uploads/Lotus_LocoFaultData_25092025_05102025.csv"


# ════════════════════════════════════════════════════════════
#  FIXTURES
# ════════════════════════════════════════════════════════════

@pytest.fixture(scope="session")
def raw_signal():
    return pd.read_csv(FULL_SIGNAL_CSV, nrows=10_000, low_memory=False)

@pytest.fixture(scope="session")
def raw_fault():
    return pd.read_csv(FULL_FAULT_CSV, low_memory=False)

@pytest.fixture(scope="session")
def clean_signal(raw_signal):
    from etl.cleaning import clean_signal_data
    return clean_signal_data(raw_signal)

@pytest.fixture(scope="session")
def clean_fault(raw_fault):
    from etl.cleaning import clean_fault_data
    return clean_fault_data(raw_fault)

@pytest.fixture(scope="session")
def merged(clean_signal, clean_fault):
    from etl.fault_labeling import merge_fault_signal
    return merge_fault_signal(clean_signal, clean_fault)

@pytest.fixture(scope="session")
def labeled(merged, clean_fault):
    from etl.fault_labeling import create_labeled_windows
    return create_labeled_windows(merged, clean_fault)


# ════════════════════════════════════════════════════════════
#  INGESTION TESTS
# ════════════════════════════════════════════════════════════

class TestIngestion:
    def test_signal_loads(self, raw_signal):
        assert len(raw_signal) > 0
        assert "locoid" in raw_signal.columns
        assert "devicetime" in raw_signal.columns

    def test_signal_has_172_cols(self, raw_signal):
        # Allow ±5 columns for schema variations
        assert 165 <= len(raw_signal.columns) <= 180, \
            f"Expected ~172 columns, got {len(raw_signal.columns)}"

    def test_fault_loads(self, raw_fault):
        assert len(raw_fault) > 0
        assert "LFDId" in raw_fault.columns
        assert "FaultText" in raw_fault.columns
        assert "locoid" in raw_fault.columns

    def test_fault_has_expected_locos(self, raw_fault):
        locos = set(raw_fault["locoid"].astype(str).unique())
        expected = {"30114", "38887", "42397", "42605", "65102B"}
        assert len(locos.intersection(expected)) > 0, \
            f"No expected locos found. Got: {locos}"


# ════════════════════════════════════════════════════════════
#  SIGNAL CLEANING TESTS
# ════════════════════════════════════════════════════════════

class TestSignalCleaning:
    def test_timestamps_are_datetime(self, clean_signal):
        assert pd.api.types.is_datetime64_any_dtype(clean_signal["devicetime"]), \
            "devicetime should be datetime64"

    def test_no_null_timestamps(self, clean_signal):
        assert clean_signal["devicetime"].isnull().sum() == 0, \
            "No null timestamps should remain after cleaning"

    def test_battery_voltage_in_range(self, clean_signal):
        if "xu_battery" in clean_signal.columns:
            valid = clean_signal["xu_battery"].dropna()
            assert valid.min() >= 80, f"Battery min too low: {valid.min()}"
            assert valid.max() <= 135, f"Battery max too high: {valid.max()}"

    def test_speed_non_negative(self, clean_signal):
        if "gpsspeed" in clean_signal.columns:
            valid = clean_signal["gpsspeed"].dropna()
            assert (valid < 0).sum() == 0, "Negative speed values should be cleaned"
            assert valid.max() <= 160, f"Speed max too high: {valid.max()}"

    def test_binary_cols_are_01(self, clean_signal):
        from config.settings import BINARY_SIGNAL_COLS
        for col in BINARY_SIGNAL_COLS:
            if col not in clean_signal.columns:
                continue
            unique_vals = set(clean_signal[col].dropna().unique())
            assert unique_vals.issubset({0, 1, 0.0, 1.0}), \
                f"Binary column {col} has non-0/1 values: {unique_vals}"

    def test_sorted_by_loco_time(self, clean_signal):
        for loco, group in clean_signal.groupby("locoid"):
            times = group["devicetime"].values
            assert (times[:-1] <= times[1:]).all(), \
                f"Loco {loco} signal data is not sorted by time"

    def test_no_exact_duplicates(self, clean_signal):
        dupes = clean_signal.duplicated(subset=["locoid", "devicetime"])
        assert dupes.sum() == 0, f"Found {dupes.sum()} duplicate rows"

    def test_motor_temp_range(self, clean_signal):
        temp_cols = ["xtempmotor1_2", "xtempmotor2_2", "xtempmotor3_2"]
        for col in temp_cols:
            if col in clean_signal.columns:
                valid = clean_signal[col].dropna()
                assert valid.max() <= 150, f"{col} max temp too high: {valid.max()}"


# ════════════════════════════════════════════════════════════
#  FAULT CLEANING TESTS
# ════════════════════════════════════════════════════════════

class TestFaultCleaning:
    def test_no_null_fault_text(self, clean_fault):
        assert clean_fault["FaultText"].isnull().sum() == 0, \
            "All null FaultText rows should be dropped"

    def test_fault_categories_assigned(self, clean_fault):
        assert "fault_category" in clean_fault.columns
        valid_cats = {"emergency_brake", "traction_fault", "power_fault",
                      "communication_fault", "other"}
        unique_cats = set(clean_fault["fault_category"].unique())
        assert unique_cats.issubset(valid_cats), \
            f"Unknown categories found: {unique_cats - valid_cats}"

    def test_fault_datetime_exists(self, clean_fault):
        assert "fault_datetime" in clean_fault.columns

    def test_no_duplicate_faults(self, clean_fault):
        dupes = clean_fault.duplicated(subset=["locoid", "fault_datetime", "FaultText"])
        assert dupes.sum() == 0, f"Found {dupes.sum()} duplicate fault records"

    def test_emergency_brake_category(self, clean_fault):
        """Emergency brake faults should be in emergency_brake category."""
        emg_faults = clean_fault[
            clean_fault["FaultText"].str.lower().str.contains("emergency", na=False)
        ]
        if len(emg_faults) > 0:
            # At least 50% should map to emergency_brake
            correct = (emg_faults["fault_category"] == "emergency_brake").mean()
            assert correct >= 0.5, f"Emergency brake categorization too low: {correct:.1%}"


# ════════════════════════════════════════════════════════════
#  MERGE TESTS
# ════════════════════════════════════════════════════════════

class TestMerge:
    def test_merged_has_fault_columns(self, merged):
        expected_cols = ["matched_fault_id", "matched_fault_text",
                         "matched_fault_category", "fault_match_delta_sec"]
        for col in expected_cols:
            assert col in merged.columns, f"Missing merge column: {col}"

    def test_match_delta_within_tolerance(self, merged):
        matched = merged[merged["fault_match_delta_sec"].notna()]
        if len(matched) > 0:
            from config.settings import FAULT_MATCH_TOLERANCE_SEC
            assert matched["fault_match_delta_sec"].max() <= FAULT_MATCH_TOLERANCE_SEC, \
                "Some matches exceed tolerance window"

    def test_match_rate_reasonable(self, merged, clean_fault):
        matched = merged["matched_fault_id"].notna().sum()
        total_faults = len(clean_fault.dropna(subset=["fault_datetime"]))
        match_rate = matched / max(1, total_faults)
        assert match_rate > 0.1, \
            f"Match rate too low: {match_rate:.1%} — check timestamp alignment"


# ════════════════════════════════════════════════════════════
#  LABELING TESTS
# ════════════════════════════════════════════════════════════

class TestLabeling:
    def test_label_column_exists(self, labeled):
        assert "label" in labeled.columns

    def test_label_values_valid(self, labeled):
        valid_labels = {"normal", "emergency_brake", "traction_fault",
                        "power_fault", "communication_fault", "other"}
        unique_labels = set(labeled["label"].unique())
        assert unique_labels.issubset(valid_labels), \
            f"Invalid labels: {unique_labels - valid_labels}"

    def test_normal_class_exists(self, labeled):
        assert (labeled["label"] == "normal").sum() > 0, \
            "No normal rows — something went wrong"

    def test_fault_class_exists(self, labeled):
        fault_rows = (labeled["label"] != "normal").sum()
        assert fault_rows > 0, "No fault-labeled rows found"

    def test_minutes_to_fault_positive(self, labeled):
        fault_rows = labeled[labeled["label"] != "normal"]
        if len(fault_rows) > 0:
            valid_mtf = fault_rows["minutes_to_fault"].dropna()
            # Most should be positive (before fault), allow small buffer
            assert (valid_mtf >= -5).mean() > 0.95, \
                "Too many negative minutes_to_fault values"


# ════════════════════════════════════════════════════════════
#  FEATURE ENGINEERING TESTS
# ════════════════════════════════════════════════════════════

class TestFeatureEngineering:
    @pytest.fixture(scope="class")
    def features(self, labeled):
        from etl.feature_engineering import engineer_features
        # Use small subset for speed
        sample = labeled.head(5000).copy()
        return engineer_features(sample)

    def test_rolling_features_created(self, features):
        roll_cols = [c for c in features.columns if "_roll" in c]
        assert len(roll_cols) > 10, f"Too few rolling features: {len(roll_cols)}"

    def test_health_scores_in_range(self, features):
        for col in ["health_score", "health_thermal", "health_electrical",
                    "health_braking", "health_transformer"]:
            if col in features.columns:
                valid = features[col].dropna()
                assert valid.min() >= 0 and valid.max() <= 100, \
                    f"{col} out of 0–100 range: [{valid.min()}, {valid.max()}]"

    def test_temporal_features_exist(self, features):
        for col in ["hour_of_day", "day_of_week", "hour_sin", "hour_cos"]:
            assert col in features.columns, f"Missing temporal feature: {col}"

    def test_delta_features_exist(self, features):
        delta_cols = [c for c in features.columns if "_delta1" in c]
        assert len(delta_cols) > 5, "Too few delta features"

    def test_no_inf_values(self, features):
        numeric = features.select_dtypes(include=[np.number])
        inf_count = np.isinf(numeric).sum().sum()
        assert inf_count == 0, f"Found {inf_count} infinite values in features"


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
