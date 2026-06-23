"""
tests/test_batch_simulator.py

Unit tests for src/simulation/batch_simulator.py — Day 15.

Classes
-------
TestFaultProfiles        — FAULT_PROFILES structure & named-profile lookup
TestNullInjection        — null_columns injection
TestTypeErrorInjection   — type_errors injection (pandas 2.x safe)
TestOutlierInjection     — outliers injection
TestSchemaRename         — schema_renames injection
TestBatchSize            — batch_size configuration
TestRunScenario          — run_scenario() integration smoke test
TestUtilities            — list_profiles(), fault_summary()
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.simulation.batch_simulator import BatchSimulator, FAULT_PROFILES


# ─────────────────────────────────────────────
# Shared fixtures
# ─────────────────────────────────────────────

COLS = ["fare_amount", "trip_distance", "passenger_count",
        "tip_amount", "total_amount"]

def _make_base(n: int = 1000) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    return pd.DataFrame({
        "fare_amount":    rng.uniform(3, 80, n),
        "trip_distance":  rng.uniform(0, 20, n),
        "passenger_count": rng.integers(1, 5, n).astype(float),
        "tip_amount":     rng.uniform(0, 15, n),
        "total_amount":   rng.uniform(5, 100, n),
    })

def _make_profile(cols=None) -> dict:
    cols = cols or COLS
    return {
        "schema": {
            "expected_columns": cols,
            "expected_dtypes": {c: "float64" for c in cols},
        },
        "null_thresholds": {"columns": {c: 0.0 for c in cols}},
        "value_ranges": {"columns": {}},
        "valid_categories": {},
        "duplicate_key_fields": [],
    }

@pytest.fixture
def sim():
    return BatchSimulator(_make_base(), _make_profile(), rng_seed=42)


# ─────────────────────────────────────────────
# TestFaultProfiles
# ─────────────────────────────────────────────

class TestFaultProfiles:
    def test_profiles_dict_not_empty(self):
        assert len(FAULT_PROFILES) > 0

    def test_clean_profile_is_empty_dict(self):
        assert FAULT_PROFILES["clean"] == {}

    def test_all_profiles_are_dicts(self):
        for name, cfg in FAULT_PROFILES.items():
            assert isinstance(cfg, dict), f"{name} is not a dict"

    def test_named_profile_resolves(self, sim):
        df = sim.generate_batch("clean")
        assert isinstance(df, pd.DataFrame)

    def test_unknown_profile_raises(self, sim):
        with pytest.raises(ValueError, match="Unknown fault profile"):
            sim.generate_batch("nonexistent_profile_xyz")

    def test_none_config_returns_clean_batch(self, sim):
        df = sim.generate_batch(None)
        assert df.notna().all().all()


# ─────────────────────────────────────────────
# TestNullInjection
# ─────────────────────────────────────────────

class TestNullInjection:
    def test_null_count_approximately_correct(self, sim):
        df = sim.generate_batch({"null_columns": {"fare_amount": 0.10}})
        null_frac = df["fare_amount"].isna().mean()
        assert 0.05 <= null_frac <= 0.20

    def test_only_specified_column_has_nulls(self, sim):
        df = sim.generate_batch({"null_columns": {"fare_amount": 0.10}})
        assert df["trip_distance"].notna().all()

    def test_multi_column_null_injection(self, sim):
        df = sim.generate_batch({
            "null_columns": {"fare_amount": 0.10, "trip_distance": 0.10}
        })
        assert df["fare_amount"].isna().any()
        assert df["trip_distance"].isna().any()

    def test_missing_column_ignored_gracefully(self, sim):
        df = sim.generate_batch({"null_columns": {"nonexistent_col": 0.50}})
        assert isinstance(df, pd.DataFrame)

    def test_zero_fraction_injects_at_least_one(self, sim):
        # fraction=0 should inject at least 1 row (max(1, int(0*n)))
        df = sim.generate_batch({"null_columns": {"fare_amount": 0.0}})
        assert df["fare_amount"].isna().sum() >= 1


# ─────────────────────────────────────────────
# TestTypeErrorInjection
# ─────────────────────────────────────────────

class TestTypeErrorInjection:
    def test_string_values_injected(self, sim):
        df = sim.generate_batch({"type_errors": {"trip_distance": 0.10}})
        assert (df["trip_distance"] == "UNKNOWN").any()

    def test_type_error_fraction_approximate(self, sim):
        df = sim.generate_batch({"type_errors": {"trip_distance": 0.10}})
        n_err = (df["trip_distance"] == "UNKNOWN").sum()
        assert 0.05 * len(df) <= n_err <= 0.20 * len(df)

    def test_only_specified_column_has_strings(self, sim):
        df = sim.generate_batch({"type_errors": {"trip_distance": 0.10}})
        # fare_amount should still be numeric (no strings)
        numeric = pd.to_numeric(df["fare_amount"], errors="coerce")
        assert numeric.notna().all()

    def test_column_widened_to_object_dtype(self, sim):
        df = sim.generate_batch({"type_errors": {"trip_distance": 0.10}})
        assert df["trip_distance"].dtype == object


# ─────────────────────────────────────────────
# TestOutlierInjection
# ─────────────────────────────────────────────

class TestOutlierInjection:
    def test_outliers_exceed_normal_range(self, sim):
        df = sim.generate_batch({"outliers": {"total_amount": 0.05}})
        numeric = pd.to_numeric(df["total_amount"], errors="coerce")
        assert numeric.max() > 500  # baseline max ~100, extreme = 10×

    def test_outlier_count_approximate(self, sim):
        df = sim.generate_batch({"outliers": {"total_amount": 0.05}})
        numeric = pd.to_numeric(df["total_amount"], errors="coerce")
        n_extreme = (numeric > 500).sum()
        assert n_extreme >= 1

    def test_missing_column_ignored(self, sim):
        df = sim.generate_batch({"outliers": {"ghost_column": 0.05}})
        assert isinstance(df, pd.DataFrame)


# ─────────────────────────────────────────────
# TestSchemaRename
# ─────────────────────────────────────────────

class TestSchemaRename:
    def test_column_renamed(self, sim):
        df = sim.generate_batch({"schema_renames": {"fare_amount": "fare_amt"}})
        assert "fare_amt" in df.columns
        assert "fare_amount" not in df.columns

    def test_other_columns_unchanged(self, sim):
        df = sim.generate_batch({"schema_renames": {"fare_amount": "fare_amt"}})
        assert "trip_distance" in df.columns

    def test_rename_nonexistent_column_ignored(self, sim):
        df = sim.generate_batch({"schema_renames": {"ghost_col": "new_name"}})
        assert "new_name" not in df.columns

    def test_multiple_renames(self, sim):
        df = sim.generate_batch({
            "schema_renames": {"fare_amount": "fare_amt", "tip_amount": "tip"}
        })
        assert "fare_amt" in df.columns
        assert "tip" in df.columns


# ─────────────────────────────────────────────
# TestBatchSize
# ─────────────────────────────────────────────

class TestBatchSize:
    def test_default_batch_size(self, sim):
        df = sim.generate_batch()
        assert len(df) == BatchSimulator.DEFAULT_BATCH_SIZE

    def test_custom_batch_size(self, sim):
        df = sim.generate_batch({"batch_size": 200})
        assert len(df) == 200

    def test_batch_is_subset_of_base(self, sim):
        df = sim.generate_batch()
        assert len(df) <= len(sim.base_df)


# ─────────────────────────────────────────────
# TestRunScenario
# ─────────────────────────────────────────────

class TestRunScenario:
    def test_returns_df_and_report(self, sim):
        calls = []
        def mock_pipeline(df, profile=None, batch_id=None, **kw):
            calls.append((len(df), batch_id))
            return df.copy(), {"batch_id": batch_id, "summary": {}}
        healed, report = sim.run_scenario("clean", mock_pipeline, batch_id="b1")
        assert isinstance(healed, pd.DataFrame)
        assert isinstance(report, dict)
        assert calls[0][1] == "b1"

    def test_kwargs_forwarded(self, sim):
        received = {}
        def mock_pipeline(df, profile=None, batch_id=None, **kw):
            received.update(kw)
            return df, {}
        sim.run_scenario("clean", mock_pipeline, extra_param=42)
        assert received.get("extra_param") == 42


# ─────────────────────────────────────────────
# TestUtilities
# ─────────────────────────────────────────────

class TestUtilities:
    def test_list_profiles_returns_sorted_list(self):
        profiles = BatchSimulator.list_profiles()
        assert isinstance(profiles, list)
        assert profiles == sorted(profiles)
        assert "clean" in profiles
        assert "cascade" in profiles

    def test_fault_summary_none_is_clean(self, sim):
        assert sim.fault_summary(None) == "clean"

    def test_fault_summary_string_passthrough(self, sim):
        assert sim.fault_summary("cascade") == "cascade"

    def test_fault_summary_dict_describes_faults(self, sim):
        cfg = {"null_columns": {"fare_amount": 0.10}}
        summary = sim.fault_summary(cfg)
        assert "null" in summary
        assert "fare_amount" in summary

    def test_fault_summary_empty_dict_is_clean(self, sim):
        assert sim.fault_summary({}) == "clean"
