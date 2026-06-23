"""
tests/test_stream_simulator.py

Day 24 — Stream Simulator test suite

Verifies that StreamSimulator correctly generates batches, injects faults,
runs the agent pipeline, and aggregates stream-level metrics.

Test classes
────────────
TestStreamSimulatorInit      (5)  — init stores base_df, profile, FAULT_SCENARIOS
TestSampleBatch              (6)  — correct size, columns, index, reproducibility
TestPickScenario             (5)  — fault_rate extremes, valid names, clean selection
TestInject                   (6)  — clean/nulls/outliers/mixed manifests and DataFrames
TestRunStream               (10)  — result shape, convergence, per-batch keys, errors
TestSummary                  (7)  — aggregated counts, averages, all_converged flag
TestFaultRateExtremes        (3)  — 0.0 / 1.0 / single-batch edge cases

Total: 42 tests
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.simulation.stream_simulator import StreamSimulator


# ─────────────────────────────────────────────────────────────
# Shared fixtures
# ─────────────────────────────────────────────────────────────

COLS = ["fare_amount", "trip_distance", "tip_amount", "total_amount", "passenger_count"]


def _make_base_df(n: int = 200) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    return pd.DataFrame({
        "fare_amount":     rng.uniform(5.0,  50.0, n),
        "trip_distance":   rng.uniform(0.5,  20.0, n),
        "tip_amount":      rng.uniform(0.0,  20.0, n),
        "total_amount":    rng.uniform(5.0, 100.0, n),
        "passenger_count": rng.integers(1, 7, n).astype(float),
    })


def _make_profile() -> dict:
    return {
        "dataset": "test",
        "schema": {
            "expected_columns": COLS,
            "expected_dtypes":  {c: "float64" for c in COLS},
        },
        "null_thresholds": {"columns": {c: 0.0 for c in COLS}},
        "value_ranges": {
            "columns": {
                "fare_amount":     {"min": 2.5,  "max": 200.0},
                "trip_distance":   {"min": 0.01, "max":  50.0},
                "tip_amount":      {"min": 0.0,  "max": 100.0},
                "total_amount":    {"min": 2.5,  "max": 300.0},
                "passenger_count": {"min": 1.0,  "max":   6.0},
            }
        },
        "valid_categories":     {},
        "duplicate_key_fields": [],
    }


def _make_sim(seed: int = 42) -> StreamSimulator:
    return StreamSimulator(_make_base_df(), _make_profile(), rng_seed=seed)


# ─────────────────────────────────────────────────────────────
# TestStreamSimulatorInit
# ─────────────────────────────────────────────────────────────

class TestStreamSimulatorInit:
    def test_init_no_error(self):
        sim = _make_sim()
        assert sim is not None

    def test_base_df_stored(self):
        df  = _make_base_df()
        sim = StreamSimulator(df, _make_profile())
        assert len(sim._base_df) == len(df)

    def test_profile_stored(self):
        profile = _make_profile()
        sim     = StreamSimulator(_make_base_df(), profile)
        assert sim._profile is profile

    def test_fault_scenarios_has_four(self):
        assert len(StreamSimulator.FAULT_SCENARIOS) == 4

    def test_clean_scenario_is_none(self):
        assert StreamSimulator.FAULT_SCENARIOS["clean"] is None


# ─────────────────────────────────────────────────────────────
# TestSampleBatch
# ─────────────────────────────────────────────────────────────

class TestSampleBatch:
    def test_returns_dataframe(self):
        sim = _make_sim()
        assert isinstance(sim._sample_batch(50), pd.DataFrame)

    def test_correct_row_count(self):
        sim = _make_sim()
        assert len(sim._sample_batch(75)) == 75

    def test_correct_columns(self):
        sim = _make_sim()
        assert list(sim._sample_batch(10).columns) == COLS

    def test_index_reset(self):
        sim = _make_sim()
        batch = sim._sample_batch(30)
        assert list(batch.index) == list(range(30))

    def test_values_within_base_range(self):
        base = _make_base_df()
        sim  = StreamSimulator(base, _make_profile())
        batch = sim._sample_batch(100)
        # All fare_amount values must come from the base DataFrame
        base_vals = set(base["fare_amount"].round(6))
        for v in batch["fare_amount"].round(6):
            assert v in base_vals

    def test_reproducible_with_same_seed(self):
        sim1 = StreamSimulator(_make_base_df(), _make_profile(), rng_seed=7)
        sim2 = StreamSimulator(_make_base_df(), _make_profile(), rng_seed=7)
        pd.testing.assert_frame_equal(sim1._sample_batch(50), sim2._sample_batch(50))


# ─────────────────────────────────────────────────────────────
# TestPickScenario
# ─────────────────────────────────────────────────────────────

class TestPickScenario:
    def test_fault_rate_zero_always_clean(self):
        sim = _make_sim()
        for _ in range(20):
            assert sim._pick_scenario(0.0) == "clean"

    def test_fault_rate_one_never_clean(self):
        sim = _make_sim(seed=99)
        for _ in range(20):
            assert sim._pick_scenario(1.0) != "clean"

    def test_returns_valid_scenario_name(self):
        sim = _make_sim()
        valid = set(StreamSimulator.FAULT_SCENARIOS.keys())
        for _ in range(30):
            assert sim._pick_scenario(0.5) in valid

    def test_returns_string(self):
        sim = _make_sim()
        assert isinstance(sim._pick_scenario(0.5), str)

    def test_non_clean_scenarios_have_config(self):
        for name, cfg in StreamSimulator.FAULT_SCENARIOS.items():
            if name != "clean":
                assert cfg is not None
                assert isinstance(cfg, dict)


# ─────────────────────────────────────────────────────────────
# TestInject
# ─────────────────────────────────────────────────────────────

class TestInject:
    def test_clean_returns_empty_injections(self):
        sim = _make_sim()
        _, manifest = sim._inject(_make_base_df(50), "clean", "b0")
        assert manifest["injections"] == []

    def test_clean_df_unchanged(self):
        sim = _make_sim()
        df  = _make_base_df(50)
        broken, _ = sim._inject(df.copy(), "clean", "b0")
        pd.testing.assert_frame_equal(broken, df)

    def test_nulls_scenario_injects_nulls(self):
        sim = _make_sim()
        broken, manifest = sim._inject(_make_base_df(100), "nulls", "b1")
        assert "nulls" in manifest["injection_types"]
        assert broken["fare_amount"].isna().sum() > 0

    def test_outliers_scenario_injects_outliers(self):
        sim = _make_sim()
        broken, manifest = sim._inject(_make_base_df(100), "outliers", "b2")
        assert "outliers" in manifest["injection_types"]
        assert broken["trip_distance"].eq(999.0).sum() > 0

    def test_mixed_scenario_injects_both(self):
        sim = _make_sim()
        broken, manifest = sim._inject(_make_base_df(200), "mixed", "b3")
        assert "nulls" in manifest["injection_types"]
        assert "outliers" in manifest["injection_types"]

    def test_manifest_has_required_keys(self):
        sim = _make_sim()
        _, manifest = sim._inject(_make_base_df(50), "nulls", "b4")
        for key in ("batch_id", "source_rows", "injections", "injection_types"):
            assert key in manifest


# ─────────────────────────────────────────────────────────────
# TestRunStream
# ─────────────────────────────────────────────────────────────

class TestRunStream:
    @pytest.fixture(scope="class")
    def results(self):
        sim = StreamSimulator(_make_base_df(), _make_profile(), rng_seed=5)
        return sim.run(n_batches=6, batch_size=100, fault_rate=0.6)

    def test_returns_list(self, results):
        assert isinstance(results, list)

    def test_correct_batch_count(self, results):
        assert len(results) == 6

    def test_each_result_is_dict(self, results):
        for r in results:
            assert isinstance(r, dict)

    def test_required_keys_present(self, results):
        required = {"batch_id","scenario","batch_size","passes","applied",
                    "advisory","error","latency_s","manifest","state"}
        for r in results:
            assert required <= r.keys()

    def test_no_errors(self, results):
        for r in results:
            assert r["error"] is None, f"Error in {r['batch_id']}: {r['error']}"

    def test_all_converged(self, results):
        for r in results:
            assert r["applied"] == 0, \
                f"{r['batch_id']} not converged: applied={r['applied']}"

    def test_passes_at_least_one(self, results):
        for r in results:
            assert r["passes"] >= 1

    def test_latency_positive(self, results):
        for r in results:
            assert r["latency_s"] > 0

    def test_scenarios_valid(self, results):
        valid = set(StreamSimulator.FAULT_SCENARIOS.keys())
        for r in results:
            assert r["scenario"] in valid

    def test_batch_size_recorded(self, results):
        for r in results:
            assert r["batch_size"] == 100


# ─────────────────────────────────────────────────────────────
# TestSummary
# ─────────────────────────────────────────────────────────────

class TestSummary:
    @pytest.fixture(scope="class")
    def report(self):
        sim = StreamSimulator(_make_base_df(), _make_profile(), rng_seed=3)
        results = sim.run(n_batches=8, batch_size=100, fault_rate=0.75)
        return StreamSimulator.summary(results)

    def test_returns_dict(self, report):
        assert isinstance(report, dict)

    def test_total_batches(self, report):
        assert report["total_batches"] == 8

    def test_all_converged_true(self, report):
        assert report["all_converged"] is True

    def test_error_batches_zero(self, report):
        assert report["error_batches"] == 0

    def test_avg_passes_positive(self, report):
        assert report["avg_passes"] >= 1.0

    def test_clean_plus_faulted_equals_total(self, report):
        assert report["clean_batches"] + report["faulted_batches"] == report["total_batches"]

    def test_avg_latency_positive(self, report):
        assert report["avg_latency_s"] > 0


# ─────────────────────────────────────────────────────────────
# TestFaultRateExtremes
# ─────────────────────────────────────────────────────────────

class TestFaultRateExtremes:
    def test_fault_rate_zero_all_clean(self):
        sim = StreamSimulator(_make_base_df(), _make_profile(), rng_seed=1)
        results = sim.run(n_batches=5, batch_size=80, fault_rate=0.0)
        report  = StreamSimulator.summary(results)
        assert report["clean_batches"] == 5
        assert report["faulted_batches"] == 0

    def test_fault_rate_one_no_clean(self):
        sim = StreamSimulator(_make_base_df(), _make_profile(), rng_seed=2)
        results = sim.run(n_batches=5, batch_size=80, fault_rate=1.0)
        report  = StreamSimulator.summary(results)
        assert report["faulted_batches"] == 5
        assert report["clean_batches"] == 0

    def test_single_batch(self):
        sim = StreamSimulator(_make_base_df(), _make_profile(), rng_seed=9)
        results = sim.run(n_batches=1, batch_size=50, fault_rate=0.5)
        assert len(results) == 1
        report = StreamSimulator.summary(results)
        assert report["total_batches"] == 1
