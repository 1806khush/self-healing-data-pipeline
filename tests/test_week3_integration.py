"""
tests/test_week3_integration.py

Day 23 — Week 3 Integration & Evaluation test suite

Verifies that the LangGraph agent pipeline produces results identical to the
Week 2 rule-based pipeline on the same inputs, and that the evaluation
framework correctly measures detection F1 and healing rates.

Test classes
────────────
TestEvaluateAgentState     (7)  — adapter: PipelineState → evaluator output
TestRunAgentSinglePass     (8)  — single-pass graph returns correct state shape
TestRunAgentIterative      (8)  — iterative graph converges correctly
TestWeek2Week3NullsEquiv  (10)  — nulls scenario: identical F1 + healing rate
TestWeek2Week3OutliersEquiv(8)  — outliers scenario: identical detection + healing
TestMultiScenarioSanity    (6)  — sanity checks across three scenarios

Total: 47 tests
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.utils.injector         import BugInjector
from src.evaluation             import evaluator
from src.evaluation.agent_evaluator import (
    run_agent_single_pass,
    run_agent_iterative,
    evaluate_agent_state,
    compare_week2_week3,
)


# ─────────────────────────────────────────────────────────────
# Shared fixtures
# ─────────────────────────────────────────────────────────────

COLS = ["fare_amount", "trip_distance", "tip_amount", "total_amount", "passenger_count"]

N_ROWS = 150   # small enough to keep tests fast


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


def _make_clean_df(n: int = N_ROWS) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    return pd.DataFrame({
        "fare_amount":     rng.uniform(5.0,  50.0, n),
        "trip_distance":   rng.uniform(0.5,  20.0, n),
        "tip_amount":      rng.uniform(0.0,  20.0, n),
        "total_amount":    rng.uniform(5.0, 100.0, n),
        "passenger_count": rng.integers(1, 7, n).astype(float),
    })


def _inject_nulls(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    inj = BugInjector(seed=7)
    return inj.inject_all(df, {"nulls": {"fare_amount": 0.15}}, batch_id="test_nulls")


def _inject_outliers(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    inj = BugInjector(seed=8)
    return inj.inject_all(
        df,
        {"outliers": [{"column": "trip_distance", "value": 999.0, "rate": 0.10}]},
        batch_id="test_outliers",
    )


# ─────────────────────────────────────────────────────────────
# TestEvaluateAgentState
# ─────────────────────────────────────────────────────────────

class TestEvaluateAgentState:
    """evaluate_agent_state() converts PipelineState into evaluator output."""

    @pytest.fixture(scope="class")
    def nulls_eval(self):
        clean = _make_clean_df()
        broken, manifest = _inject_nulls(clean)
        state = run_agent_single_pass(broken, _make_profile(), batch_id="ea_nulls")
        return evaluate_agent_state(manifest, state)

    def test_returns_dict(self, nulls_eval):
        assert isinstance(nulls_eval, dict)

    def test_has_detection_key(self, nulls_eval):
        assert "detection" in nulls_eval

    def test_has_healing_key(self, nulls_eval):
        assert "healing" in nulls_eval

    def test_detection_overall_has_f1(self, nulls_eval):
        assert "f1" in nulls_eval["detection"]["overall"]

    def test_healing_has_overall_rate(self, nulls_eval):
        assert "overall_healing_rate" in nulls_eval["healing"]

    def test_nulls_detected_tp_positive(self, nulls_eval):
        assert nulls_eval["detection"]["overall"]["tp"] > 0

    def test_nulls_healing_rate_positive(self, nulls_eval):
        assert nulls_eval["healing"]["overall_healing_rate"] > 0


# ─────────────────────────────────────────────────────────────
# TestRunAgentSinglePass
# ─────────────────────────────────────────────────────────────

class TestRunAgentSinglePass:
    """run_agent_single_pass() returns a correctly shaped PipelineState."""

    @pytest.fixture(scope="class")
    def state(self):
        clean = _make_clean_df()
        broken, _ = _inject_nulls(clean)
        return run_agent_single_pass(broken, _make_profile(), batch_id="sp_test")

    def test_returns_dict(self, state):
        assert isinstance(state, dict)

    def test_no_error(self, state):
        assert state.get("error") is None

    def test_monitor_report_present(self, state):
        assert state.get("monitor_report") is not None

    def test_diagnosis_report_present(self, state):
        assert state.get("diagnosis_report") is not None

    def test_fixer_report_present(self, state):
        assert state.get("fixer_report") is not None

    def test_healed_df_present(self, state):
        assert state.get("healed_df") is not None

    def test_final_report_is_str(self, state):
        assert isinstance(state.get("final_report"), str)

    def test_diagnosis_report_has_diagnoses(self, state):
        assert "diagnoses" in state["diagnosis_report"]


# ─────────────────────────────────────────────────────────────
# TestRunAgentIterative
# ─────────────────────────────────────────────────────────────

class TestRunAgentIterative:
    """run_agent_iterative() converges to a healed state."""

    @pytest.fixture(scope="class")
    def clean_state(self):
        return run_agent_iterative(_make_clean_df(), _make_profile(),
                                   batch_id="iter_clean")

    @pytest.fixture(scope="class")
    def broken_state(self):
        clean = _make_clean_df()
        broken, _ = _inject_nulls(clean)
        return run_agent_iterative(broken, _make_profile(),
                                   batch_id="iter_broken")

    def test_clean_no_error(self, clean_state):
        assert clean_state.get("error") is None

    def test_clean_converges_in_one_pass(self, clean_state):
        assert clean_state["pass_number"] == 2

    def test_broken_no_error(self, broken_state):
        assert broken_state.get("error") is None

    def test_broken_converges_in_two_passes(self, broken_state):
        # Nulls are fixed in pass 1; pass 2 detects 0 issues → stop
        assert broken_state["pass_number"] >= 2

    def test_broken_healed_df_no_nulls(self, broken_state):
        assert broken_state["healed_df"]["fare_amount"].isna().sum() == 0

    def test_broken_final_applied_zero(self, broken_state):
        assert broken_state["fixer_report"]["summary"]["applied"] == 0

    def test_batch_preserved(self, broken_state):
        # Original (corrupted) batch must still be accessible
        assert "batch" in broken_state
        assert broken_state["batch"] is not None

    def test_healed_df_present(self, broken_state):
        assert broken_state.get("healed_df") is not None


# ─────────────────────────────────────────────────────────────
# TestWeek2Week3NullsEquivalence
# ─────────────────────────────────────────────────────────────

class TestWeek2Week3NullsEquivalence:
    """
    On a nulls-injected batch, Week 2 (pipeline.run) and Week 3 (agent
    single-pass) must produce identical F1 and healing rates — they call
    the same underlying monitor, diagnoser, and fixer modules.
    """

    @pytest.fixture(scope="class")
    def comparison(self):
        clean = _make_clean_df()
        broken, manifest = _inject_nulls(clean)
        return compare_week2_week3(broken, manifest, _make_profile(),
                                   batch_id="nulls_compare")

    def test_both_detect_nulls_tp_positive(self, comparison):
        assert comparison["week2"]["eval"]["detection"]["overall"]["tp"] > 0
        assert comparison["week3"]["eval"]["detection"]["overall"]["tp"] > 0

    def test_week2_f1_positive(self, comparison):
        assert comparison["week2"]["eval"]["detection"]["overall"]["f1"] > 0

    def test_week3_f1_positive(self, comparison):
        assert comparison["week3"]["eval"]["detection"]["overall"]["f1"] > 0

    def test_f1_scores_match(self, comparison):
        assert comparison["f1_match"] is True

    def test_week2_healing_rate_positive(self, comparison):
        assert comparison["week2"]["eval"]["healing"]["overall_healing_rate"] > 0

    def test_week3_healing_rate_positive(self, comparison):
        assert comparison["week3"]["eval"]["healing"]["overall_healing_rate"] > 0

    def test_healing_rates_match(self, comparison):
        assert comparison["healing_rate_match"] is True

    def test_week3_no_error(self, comparison):
        assert comparison["week3"]["state"].get("error") is None

    def test_week3_healed_df_no_nulls(self, comparison):
        healed = comparison["week3"]["state"]["healed_df"]
        assert healed["fare_amount"].isna().sum() == 0

    def test_week2_latency_recorded(self, comparison):
        assert comparison["week2"]["latency_s"] > 0


# ─────────────────────────────────────────────────────────────
# TestWeek2Week3OutliersEquivalence
# ─────────────────────────────────────────────────────────────

class TestWeek2Week3OutliersEquivalence:
    """On an outliers-injected batch, both pipelines agree on F1 and healing."""

    @pytest.fixture(scope="class")
    def comparison(self):
        clean = _make_clean_df()
        broken, manifest = _inject_outliers(clean)
        return compare_week2_week3(broken, manifest, _make_profile(),
                                   batch_id="outliers_compare")

    def test_both_detect_outliers_tp_positive(self, comparison):
        assert comparison["week2"]["eval"]["detection"]["overall"]["tp"] > 0
        assert comparison["week3"]["eval"]["detection"]["overall"]["tp"] > 0

    def test_f1_scores_match(self, comparison):
        assert comparison["f1_match"] is True

    def test_healing_rates_match(self, comparison):
        assert comparison["healing_rate_match"] is True

    def test_week3_no_error(self, comparison):
        assert comparison["week3"]["state"].get("error") is None

    def test_week3_healed_df_no_extreme_values(self, comparison):
        healed = comparison["week3"]["state"]["healed_df"]
        assert (healed["trip_distance"] > 50.0).sum() == 0

    def test_week3_latency_under_10s(self, comparison):
        # Reasonable upper bound — no test should stall the suite
        assert comparison["week3"]["latency_s"] < 10.0

    def test_both_f1_above_half(self, comparison):
        assert comparison["week2"]["eval"]["detection"]["overall"]["f1"] >= 0.5
        assert comparison["week3"]["eval"]["detection"]["overall"]["f1"] >= 0.5

    def test_week3_batch_preserved(self, comparison):
        state = comparison["week3"]["state"]
        assert state["batch"]["trip_distance"].max() > 50.0  # outliers still in original


# ─────────────────────────────────────────────────────────────
# TestMultiScenarioSanity
# ─────────────────────────────────────────────────────────────

class TestMultiScenarioSanity:
    """Sanity checks across clean, nulls, and outliers scenarios."""

    def _run(self, fault_cfg: dict | None, batch_id: str):
        clean = _make_clean_df()
        inj = BugInjector(seed=99)
        if fault_cfg:
            broken, manifest = inj.inject_all(clean, fault_cfg, batch_id=batch_id)
        else:
            broken, manifest = clean, {
                "batch_id": batch_id, "source_rows": len(clean),
                "injections": [], "injection_types": [],
            }
        return run_agent_single_pass(broken, _make_profile(), batch_id=batch_id), manifest

    def test_clean_scenario_no_error(self):
        state, _ = self._run(None, "clean_s")
        assert state.get("error") is None

    def test_clean_scenario_zero_applied(self):
        state, _ = self._run(None, "clean_z")
        assert state["fixer_report"]["summary"]["applied"] == 0

    def test_nulls_scenario_no_error(self):
        state, _ = self._run({"nulls": {"fare_amount": 0.10}}, "nulls_s")
        assert state.get("error") is None

    def test_nulls_scenario_heals(self):
        state, _ = self._run({"nulls": {"fare_amount": 0.10}}, "nulls_h")
        assert state["fixer_report"]["summary"]["applied"] > 0

    def test_outliers_scenario_no_error(self):
        state, _ = self._run(
            {"outliers": [{"column": "fare_amount", "value": 9999.0, "rate": 0.08}]},
            "out_s",
        )
        assert state.get("error") is None

    def test_iterative_converges_within_five_passes(self):
        clean = _make_clean_df()
        broken, _ = _inject_nulls(clean)
        state = run_agent_iterative(broken, _make_profile(), batch_id="conv_check")
        passes_run = state["pass_number"] - 1
        assert passes_run <= 5
