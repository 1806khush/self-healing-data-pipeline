"""
tests/test_controlled_stream.py

Day 25 — Controlled Stream Simulator test suite.

Verifies that ControlledStreamSimulator correctly processes a scripted
fault schedule, detects faults, heals broken batches, passes clean batches
through without modification, and produces correct aggregate metrics.

Test classes
────────────
TestFaultScenarios           (6)  — catalogue completeness and config validity
TestHealthScore              (4)  — _health_score edge cases
TestControlledStreamInit     (5)  — constructor, schedule stored, errors
TestScheduleSummary          (5)  — output contains key strings
TestResolveEntry             (5)  — str/dict resolution, unknown scenario error
TestRunLiveClean             (6)  — clean schedule: 0 issues, 0 fixes, converged
TestRunLiveFaulted           (8)  — faulted schedule: issues_before > 0, fixes applied
TestRunLiveResultKeys        (4)  — required keys present in every result
TestHealthScoresInResults    (5)  — health_before/after ranges and direction
TestSummaryAggregation       (8)  — summary counts, averages, all_converged
TestCustomConfigEntry        (4)  — dict schedule entry works end-to-end
TestExtendedScenarios        (4)  — heavy_nulls, type_errors, schema_drift, worst_case
TestEdgeCases                (3)  — single batch, empty schedule error

Total: 67 tests
"""

from __future__ import annotations

import pytest
import numpy as np
import pandas as pd

from src.simulation.controlled_stream import (
    ControlledStreamSimulator,
    FAULT_SCENARIOS,
    _health_score,
)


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


def _make_sim(schedule: list, seed: int = 25) -> ControlledStreamSimulator:
    return ControlledStreamSimulator(_make_base_df(), _make_profile(), schedule, rng_seed=seed)


# ─────────────────────────────────────────────────────────────
# TestFaultScenarios
# ─────────────────────────────────────────────────────────────

class TestFaultScenarios:
    def test_clean_is_none(self):
        assert FAULT_SCENARIOS["clean"] is None

    def test_has_all_original_four(self):
        for name in ("clean", "nulls", "outliers", "mixed"):
            assert name in FAULT_SCENARIOS

    def test_has_heavy_nulls(self):
        assert "heavy_nulls" in FAULT_SCENARIOS

    def test_has_type_errors(self):
        assert "type_errors" in FAULT_SCENARIOS

    def test_has_schema_drift(self):
        assert "schema_drift" in FAULT_SCENARIOS

    def test_has_worst_case(self):
        assert "worst_case" in FAULT_SCENARIOS


# ─────────────────────────────────────────────────────────────
# TestHealthScore
# ─────────────────────────────────────────────────────────────

class TestHealthScore:
    def test_zero_issues_is_one(self):
        assert _health_score(0) == 1.0

    def test_ten_issues_is_zero(self):
        assert _health_score(10) == 0.0

    def test_five_issues_is_half(self):
        assert _health_score(5) == 0.5

    def test_above_scale_clamped_to_zero(self):
        assert _health_score(100) == 0.0


# ─────────────────────────────────────────────────────────────
# TestControlledStreamInit
# ─────────────────────────────────────────────────────────────

class TestControlledStreamInit:
    def test_init_no_error(self):
        sim = _make_sim(["clean"])
        assert sim is not None

    def test_schedule_stored(self):
        sched = ["clean", "nulls"]
        sim   = _make_sim(sched)
        assert sim._schedule == sched

    def test_profile_stored(self):
        profile = _make_profile()
        sim = ControlledStreamSimulator(_make_base_df(), profile, ["clean"])
        assert sim._profile is profile

    def test_base_df_stored(self):
        df  = _make_base_df(50)
        sim = ControlledStreamSimulator(df, _make_profile(), ["clean"])
        assert len(sim._base_df) == 50

    def test_empty_schedule_raises(self):
        with pytest.raises(ValueError, match="schedule"):
            ControlledStreamSimulator(_make_base_df(), _make_profile(), [])


# ─────────────────────────────────────────────────────────────
# TestScheduleSummary
# ─────────────────────────────────────────────────────────────

class TestScheduleSummary:
    def test_returns_string(self):
        sim = _make_sim(["clean", "nulls"])
        assert isinstance(sim.schedule_summary(), str)

    def test_contains_batch_count(self):
        sim = _make_sim(["clean", "nulls", "outliers"])
        assert "3" in sim.schedule_summary()

    def test_clean_entry_no_fault_tag(self):
        sim    = _make_sim(["clean"])
        summary = sim.schedule_summary()
        lines  = [l for l in summary.splitlines() if "clean" in l and "[00]" in l]
        assert lines, "clean entry not found"
        assert "FAULT" not in lines[0]

    def test_fault_entry_has_fault_tag(self):
        sim    = _make_sim(["nulls"])
        summary = sim.schedule_summary()
        assert "FAULT" in summary

    def test_custom_dict_labelled_custom(self):
        sim = _make_sim([{"nulls": {"fare_amount": 0.10}}])
        assert "custom" in sim.schedule_summary()


# ─────────────────────────────────────────────────────────────
# TestResolveEntry
# ─────────────────────────────────────────────────────────────

class TestResolveEntry:
    def test_clean_str(self):
        sim  = _make_sim(["clean"])
        name, cfg = sim._resolve_entry("clean")
        assert name == "clean"
        assert cfg is None

    def test_known_fault_str(self):
        sim  = _make_sim(["nulls"])
        name, cfg = sim._resolve_entry("nulls")
        assert name == "nulls"
        assert cfg is not None

    def test_dict_entry_named_custom(self):
        sim  = _make_sim([{"nulls": {"fare_amount": 0.05}}])
        name, cfg = sim._resolve_entry({"nulls": {"fare_amount": 0.05}})
        assert name == "custom"
        assert cfg == {"nulls": {"fare_amount": 0.05}}

    def test_unknown_str_raises(self):
        sim = _make_sim(["clean"])
        with pytest.raises(ValueError, match="Unknown scenario"):
            sim._resolve_entry("does_not_exist")

    def test_dict_entry_config_returned(self):
        custom = {"outliers": [{"column": "fare_amount", "value": 9999.0, "rate": 0.1}]}
        sim    = _make_sim([custom])
        _, cfg = sim._resolve_entry(custom)
        assert cfg == custom


# ─────────────────────────────────────────────────────────────
# TestRunLiveClean
# ─────────────────────────────────────────────────────────────

class TestRunLiveClean:
    @pytest.fixture(scope="class")
    def results(self):
        sim = _make_sim(["clean", "clean", "clean"], seed=1)
        return sim.run_live(batch_size=80, verbose=False)

    def test_returns_list(self, results):
        assert isinstance(results, list)

    def test_correct_count(self, results):
        assert len(results) == 3

    def test_zero_issues_before(self, results):
        for r in results:
            assert r["issues_before"] == 0

    def test_zero_issues_after(self, results):
        for r in results:
            assert r["issues_after"] == 0

    def test_zero_applied(self, results):
        for r in results:
            assert r["applied"] == 0

    def test_health_before_is_one(self, results):
        for r in results:
            assert r["health_before"] == 1.0


# ─────────────────────────────────────────────────────────────
# TestRunLiveFaulted
# ─────────────────────────────────────────────────────────────

class TestRunLiveFaulted:
    @pytest.fixture(scope="class")
    def results(self):
        sim = _make_sim(["nulls", "outliers", "mixed"], seed=2)
        return sim.run_live(batch_size=100, verbose=False)

    def test_nulls_issues_before_positive(self, results):
        r = results[0]  # nulls
        assert r["issues_before"] > 0

    def test_outliers_issues_before_positive(self, results):
        r = results[1]  # outliers
        assert r["issues_before"] > 0

    def test_mixed_issues_before_positive(self, results):
        r = results[2]  # mixed
        assert r["issues_before"] > 0

    def test_nulls_healed(self, results):
        r = results[0]
        assert r["issues_after"] == 0 or r["applied"] > 0

    def test_outliers_healed(self, results):
        r = results[1]
        assert r["issues_after"] == 0 or r["applied"] > 0

    def test_no_errors(self, results):
        for r in results:
            assert r["error"] is None

    def test_latency_positive(self, results):
        for r in results:
            assert r["latency_s"] > 0

    def test_passes_at_least_one(self, results):
        for r in results:
            assert r["passes"] >= 1


# ─────────────────────────────────────────────────────────────
# TestRunLiveResultKeys
# ─────────────────────────────────────────────────────────────

class TestRunLiveResultKeys:
    @pytest.fixture(scope="class")
    def results(self):
        sim = _make_sim(["clean", "nulls"], seed=3)
        return sim.run_live(batch_size=60, verbose=False)

    def test_required_keys_present(self, results):
        required = {
            "batch_id", "batch_index", "scenario", "batch_size",
            "issues_before", "issues_after", "health_before", "health_after",
            "passes", "applied", "advisory", "latency_s", "error",
            "manifest", "state",
        }
        for r in results:
            assert required <= r.keys()

    def test_batch_index_sequential(self, results):
        for i, r in enumerate(results):
            assert r["batch_index"] == i

    def test_batch_size_recorded(self, results):
        for r in results:
            assert r["batch_size"] == 60

    def test_scenario_matches_schedule(self, results):
        schedule = ["clean", "nulls"]
        for r, s in zip(results, schedule):
            assert r["scenario"] == s


# ─────────────────────────────────────────────────────────────
# TestHealthScoresInResults
# ─────────────────────────────────────────────────────────────

class TestHealthScoresInResults:
    @pytest.fixture(scope="class")
    def results(self):
        sim = _make_sim(["clean", "nulls", "outliers"], seed=4)
        return sim.run_live(batch_size=100, verbose=False)

    def test_health_before_in_unit_range(self, results):
        for r in results:
            assert 0.0 <= r["health_before"] <= 1.0

    def test_health_after_in_unit_range(self, results):
        for r in results:
            assert 0.0 <= r["health_after"] <= 1.0

    def test_clean_health_before_is_one(self, results):
        r = results[0]  # clean
        assert r["health_before"] == 1.0

    def test_faulted_health_before_less_than_one(self, results):
        for r in results[1:]:  # nulls, outliers
            assert r["health_before"] < 1.0

    def test_health_after_geq_health_before_for_faulted(self, results):
        # Healing should not make things worse
        for r in results[1:]:
            assert r["health_after"] >= r["health_before"]


# ─────────────────────────────────────────────────────────────
# TestSummaryAggregation
# ─────────────────────────────────────────────────────────────

class TestSummaryAggregation:
    @pytest.fixture(scope="class")
    def report(self):
        sim = _make_sim(
            ["clean", "clean", "nulls", "outliers", "mixed", "clean"],
            seed=5,
        )
        results = sim.run_live(batch_size=80, verbose=False)
        return ControlledStreamSimulator.summary(results)

    def test_returns_dict(self, report):
        assert isinstance(report, dict)

    def test_total_batches(self, report):
        assert report["total_batches"] == 6

    def test_clean_count(self, report):
        assert report["clean_batches"] == 3

    def test_faulted_count(self, report):
        assert report["faulted_batches"] == 3

    def test_error_batches_zero(self, report):
        assert report["error_batches"] == 0

    def test_all_converged(self, report):
        assert report["all_converged"] is True

    def test_avg_health_after_geq_before(self, report):
        assert report["avg_health_after"] >= report["avg_health_before"]

    def test_healing_delta_non_negative(self, report):
        assert report["healing_delta"] >= 0.0


# ─────────────────────────────────────────────────────────────
# TestCustomConfigEntry
# ─────────────────────────────────────────────────────────────

class TestCustomConfigEntry:
    @pytest.fixture(scope="class")
    def results(self):
        custom = {"nulls": {"trip_distance": 0.10}}
        sim    = _make_sim([custom], seed=6)
        return sim.run_live(batch_size=80, verbose=False)

    def test_single_result(self, results):
        assert len(results) == 1

    def test_scenario_is_custom(self, results):
        assert results[0]["scenario"] == "custom"

    def test_issues_detected(self, results):
        assert results[0]["issues_before"] > 0

    def test_no_error(self, results):
        assert results[0]["error"] is None


# ─────────────────────────────────────────────────────────────
# TestExtendedScenarios
# ─────────────────────────────────────────────────────────────

class TestExtendedScenarios:
    """Verify the four new Day-25 scenarios inject detectable faults."""

    @pytest.fixture(scope="class")
    def results(self):
        sim = _make_sim(
            ["heavy_nulls", "type_errors", "schema_drift", "worst_case"],
            seed=7,
        )
        return sim.run_live(batch_size=150, verbose=False)

    def test_heavy_nulls_detected(self, results):
        assert results[0]["issues_before"] > 0

    def test_type_errors_detected(self, results):
        assert results[1]["issues_before"] > 0

    def test_schema_drift_detected(self, results):
        assert results[2]["issues_before"] > 0

    def test_worst_case_detected(self, results):
        assert results[3]["issues_before"] > 0


# ─────────────────────────────────────────────────────────────
# TestEdgeCases
# ─────────────────────────────────────────────────────────────

class TestEdgeCases:
    def test_single_clean_batch(self):
        sim     = _make_sim(["clean"], seed=8)
        results = sim.run_live(batch_size=50, verbose=False)
        assert len(results) == 1
        assert results[0]["issues_before"] == 0

    def test_single_faulted_batch(self):
        sim     = _make_sim(["nulls"], seed=9)
        results = sim.run_live(batch_size=50, verbose=False)
        assert len(results) == 1
        assert results[0]["issues_before"] > 0

    def test_summary_empty_returns_defaults(self):
        report = ControlledStreamSimulator.summary([])
        assert report["total_batches"] == 0
        assert report["all_converged"] is True
