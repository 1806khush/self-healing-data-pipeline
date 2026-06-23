"""
tests/test_diagnoser_agent.py

Day 18 — Tests for src/agents/diagnoser_agent.py

All tests use a synthetic profile + DataFrame (same pattern as
test_monitor_agent.py) so they are deterministic and free of advisory noise.

Test classes
────────────
TestDiagnoserNodeCleanBatch     — clean data → 0 issues → 0 diagnoses
TestDiagnoserNodeBrokenBatch    — injected faults → diagnoses produced per type
TestDiagnoserNodeStateIO        — correct state keys read/written; no passthrough leaks
TestDiagnoserNodeErrorHandling  — error field set on bad input; skip on prior error
TestDiagnoserNodeViaGraph       — 2-node graph (monitor → diagnoser) compiles and runs
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.agents.diagnoser_agent import diagnoser_node, make_diagnoser_graph
from src.agents.monitor_agent import monitor_node
from src.agents.graph_state import make_initial_state, PipelineState


# ─────────────────────────────────────────────────────────────
# Shared helpers and fixtures
# ─────────────────────────────────────────────────────────────

COLS = ["fare_amount", "trip_distance", "tip_amount",
        "total_amount", "passenger_count"]


def _make_profile(cols=None) -> dict:
    """Minimal synthetic profile — no statistics, no key-dup fields."""
    c = cols or COLS
    return {
        "dataset": "synthetic_test",
        "schema": {
            "expected_columns": c,
            "expected_dtypes": {col: "float64" for col in c},
        },
        "null_thresholds": {"columns": {col: 0.0 for col in c}},
        "value_ranges": {
            "columns": {
                "fare_amount":     {"min": 2.5,  "max": 200.0},
                "trip_distance":   {"min": 0.01, "max": 50.0},
                "tip_amount":      {"min": 0.0,  "max": 100.0},
                "total_amount":    {"min": 2.5,  "max": 300.0},
                "passenger_count": {"min": 1.0,  "max": 6.0},
            }
        },
        "valid_categories": {},
        "duplicate_key_fields": [],
    }


def _make_clean_df(n: int = 200, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "fare_amount":     rng.uniform(9.0,  19.0, n),
        "trip_distance":   rng.uniform(1.0,   3.0, n),
        "tip_amount":      rng.uniform(0.5,   3.0, n),
        "total_amount":    rng.uniform(16.0, 27.0, n),
        "passenger_count": rng.integers(1, 4, n).astype(float),
    })


def _run_monitor(df, profile, batch_id="test") -> PipelineState:
    """Build initial state, run monitor_node, return updated state."""
    state = make_initial_state(df, profile, batch_id=batch_id)
    state.update(monitor_node(state))
    return state


@pytest.fixture
def profile():
    return _make_profile()


@pytest.fixture
def clean_df():
    return _make_clean_df()


@pytest.fixture
def clean_state_after_monitor(clean_df, profile):
    return _run_monitor(clean_df, profile, batch_id="test_clean")


# ─────────────────────────────────────────────────────────────
# Class 1 — Clean batch
# ─────────────────────────────────────────────────────────────

class TestDiagnoserNodeCleanBatch:
    """Clean data → 0 issues → diagnoser produces 0 diagnoses."""

    def test_returns_dict(self, clean_state_after_monitor):
        result = diagnoser_node(clean_state_after_monitor)
        assert isinstance(result, dict)

    def test_diagnosis_report_key_present(self, clean_state_after_monitor):
        result = diagnoser_node(clean_state_after_monitor)
        assert "diagnosis_report" in result

    def test_zero_diagnoses_on_clean(self, clean_state_after_monitor):
        result = diagnoser_node(clean_state_after_monitor)
        assert result["diagnosis_report"]["summary"]["total_diagnoses"] == 0

    def test_zero_auto_apply_on_clean(self, clean_state_after_monitor):
        result = diagnoser_node(clean_state_after_monitor)
        assert result["diagnosis_report"]["summary"]["auto_apply"] == 0

    def test_action_plan_empty_on_clean(self, clean_state_after_monitor):
        result = diagnoser_node(clean_state_after_monitor)
        assert result["diagnosis_report"]["action_plan"] == []

    def test_diagnoses_list_empty_on_clean(self, clean_state_after_monitor):
        result = diagnoser_node(clean_state_after_monitor)
        assert result["diagnosis_report"]["diagnoses"] == []

    def test_batch_id_preserved(self, clean_state_after_monitor):
        result = diagnoser_node(clean_state_after_monitor)
        assert result["diagnosis_report"]["batch_id"] == "test_clean"

    def test_timestamp_present(self, clean_state_after_monitor):
        result = diagnoser_node(clean_state_after_monitor)
        assert "timestamp" in result["diagnosis_report"]

    def test_no_error_on_clean(self, clean_state_after_monitor):
        result = diagnoser_node(clean_state_after_monitor)
        assert "error" not in result or result.get("error") is None

    def test_total_issues_zero_on_clean(self, clean_state_after_monitor):
        result = diagnoser_node(clean_state_after_monitor)
        assert result["diagnosis_report"]["total_issues"] == 0


# ─────────────────────────────────────────────────────────────
# Class 2 — Broken batch
# ─────────────────────────────────────────────────────────────

class TestDiagnoserNodeBrokenBatch:
    """Injected faults → correct diagnoses produced."""

    def _state(self, df, profile, batch_id="test_broken"):
        return _run_monitor(df, profile, batch_id=batch_id)

    def test_null_injection_diagnosed(self, profile):
        df = _make_clean_df()
        df.loc[:20, "fare_amount"] = np.nan
        state = self._state(df, profile)
        result = diagnoser_node(state)
        null_diags = [d for d in result["diagnosis_report"]["diagnoses"]
                      if d["column"] == "fare_amount"
                      and d["issue_type"] == "null_rate_exceeded"]
        assert len(null_diags) > 0

    def test_null_fix_strategy_is_impute_or_drop(self, profile):
        df = _make_clean_df()
        df.loc[:9, "fare_amount"] = np.nan    # ~5% → impute_median
        state = self._state(df, profile)
        result = diagnoser_node(state)
        null_diags = [d for d in result["diagnosis_report"]["diagnoses"]
                      if d["issue_type"] == "null_rate_exceeded"]
        assert len(null_diags) > 0
        valid_strategies = {"impute_median", "impute_mode",
                            "drop_rows", "replace_encoded_nulls"}
        assert null_diags[0]["fix_strategy"] in valid_strategies

    def test_outlier_below_min_diagnosed(self, profile):
        df = _make_clean_df()
        df.loc[:10, "fare_amount"] = -5.0
        state = self._state(df, profile)
        result = diagnoser_node(state)
        outlier_diags = [d for d in result["diagnosis_report"]["diagnoses"]
                         if d["issue_type"] == "below_minimum"
                         and d["column"] == "fare_amount"]
        assert len(outlier_diags) > 0

    def test_outlier_above_max_diagnosed(self, profile):
        df = _make_clean_df()
        df.loc[:10, "fare_amount"] = 9999.0
        state = self._state(df, profile)
        result = diagnoser_node(state)
        outlier_diags = [d for d in result["diagnosis_report"]["diagnoses"]
                         if d["issue_type"] == "above_maximum"
                         and d["column"] == "fare_amount"]
        assert len(outlier_diags) > 0

    def test_clamp_to_min_fix_strategy(self, profile):
        df = _make_clean_df()
        df.loc[:10, "fare_amount"] = -5.0
        state = self._state(df, profile)
        result = diagnoser_node(state)
        diags = [d for d in result["diagnosis_report"]["diagnoses"]
                 if d["column"] == "fare_amount"
                 and d["issue_type"] == "below_minimum"]
        assert diags[0]["fix_strategy"] == "clamp_to_min"

    def test_clamp_to_max_fix_strategy(self, profile):
        df = _make_clean_df()
        df.loc[:10, "fare_amount"] = 9999.0
        state = self._state(df, profile)
        result = diagnoser_node(state)
        diags = [d for d in result["diagnosis_report"]["diagnoses"]
                 if d["column"] == "fare_amount"
                 and d["issue_type"] == "above_maximum"]
        assert diags[0]["fix_strategy"] == "clamp_to_max"

    def test_clamp_fix_params_has_min_value(self, profile):
        df = _make_clean_df()
        df.loc[:10, "fare_amount"] = -5.0
        state = self._state(df, profile)
        result = diagnoser_node(state)
        diags = [d for d in result["diagnosis_report"]["diagnoses"]
                 if d["fix_strategy"] == "clamp_to_min"]
        assert len(diags) > 0
        assert "min_value" in diags[0]["fix_params"]

    def test_clamp_fix_params_has_max_value(self, profile):
        df = _make_clean_df()
        df.loc[:10, "fare_amount"] = 9999.0
        state = self._state(df, profile)
        result = diagnoser_node(state)
        diags = [d for d in result["diagnosis_report"]["diagnoses"]
                 if d["fix_strategy"] == "clamp_to_max"]
        assert len(diags) > 0
        assert "max_value" in diags[0]["fix_params"]

    def test_all_diagnoses_have_required_fields(self, profile):
        df = _make_clean_df()
        df.loc[:20, "fare_amount"] = np.nan
        df.loc[:10, "trip_distance"] = -999.0
        state = self._state(df, profile)
        result = diagnoser_node(state)
        required = ("issue_index", "detector", "column", "issue_type",
                    "severity", "root_cause", "fix_strategy",
                    "fix_params", "confidence", "requires_approval", "notes")
        for d in result["diagnosis_report"]["diagnoses"]:
            for field in required:
                assert field in d, f"Missing field: {field}"

    def test_confidence_in_range(self, profile):
        df = _make_clean_df()
        df.loc[:20, "fare_amount"] = np.nan
        state = self._state(df, profile)
        result = diagnoser_node(state)
        for d in result["diagnosis_report"]["diagnoses"]:
            assert 0.0 <= d["confidence"] <= 1.0

    def test_requires_approval_is_bool(self, profile):
        df = _make_clean_df()
        df.loc[:20, "fare_amount"] = np.nan
        state = self._state(df, profile)
        result = diagnoser_node(state)
        for d in result["diagnosis_report"]["diagnoses"]:
            assert isinstance(d["requires_approval"], bool)

    def test_action_plan_same_length_as_diagnoses(self, profile):
        df = _make_clean_df()
        df.loc[:20, "fare_amount"] = np.nan
        state = self._state(df, profile)
        result = diagnoser_node(state)
        report = result["diagnosis_report"]
        assert len(report["action_plan"]) == len(report["diagnoses"])

    def test_total_diagnoses_nonzero_on_broken(self, profile):
        df = _make_clean_df()
        df.loc[:20, "fare_amount"] = np.nan
        state = self._state(df, profile)
        result = diagnoser_node(state)
        assert result["diagnosis_report"]["summary"]["total_diagnoses"] > 0

    def test_multiple_issues_all_diagnosed(self, profile):
        df = _make_clean_df()
        df.loc[:20, "fare_amount"] = np.nan
        df.loc[:10, "trip_distance"] = -999.0
        state = self._state(df, profile)
        result = diagnoser_node(state)
        cols = {d["column"] for d in result["diagnosis_report"]["diagnoses"]}
        assert "fare_amount" in cols
        assert "trip_distance" in cols

    def test_confidence_breakdown_present(self, profile):
        df = _make_clean_df()
        df.loc[:20, "fare_amount"] = np.nan
        state = self._state(df, profile)
        result = diagnoser_node(state)
        for d in result["diagnosis_report"]["diagnoses"]:
            assert "confidence_breakdown" in d
            assert isinstance(d["confidence_breakdown"], dict)


# ─────────────────────────────────────────────────────────────
# Class 3 — State I/O
# ─────────────────────────────────────────────────────────────

class TestDiagnoserNodeStateIO:
    """diagnoser_node reads the right keys and writes only diagnosis_report."""

    def test_only_writes_diagnosis_report_on_success(self, clean_state_after_monitor):
        result = diagnoser_node(clean_state_after_monitor)
        assert "diagnosis_report" in result
        for unexpected in ("monitor_report", "fixer_report",
                           "healed_df", "final_report", "batch", "profile"):
            assert unexpected not in result

    def test_monitor_report_not_in_result(self, clean_state_after_monitor):
        result = diagnoser_node(clean_state_after_monitor)
        assert "monitor_report" not in result

    def test_profile_not_in_result(self, clean_state_after_monitor):
        result = diagnoser_node(clean_state_after_monitor)
        assert "profile" not in result

    def test_pass_number_not_in_result(self, clean_state_after_monitor):
        result = diagnoser_node(clean_state_after_monitor)
        assert "pass_number" not in result

    def test_batch_id_in_report_matches_monitor(self, clean_state_after_monitor):
        result = diagnoser_node(clean_state_after_monitor)
        assert (result["diagnosis_report"]["batch_id"] ==
                clean_state_after_monitor["monitor_report"]["batch_id"])

    def test_summary_has_required_keys(self, clean_state_after_monitor):
        result = diagnoser_node(clean_state_after_monitor)
        summary = result["diagnosis_report"]["summary"]
        for key in ("total_diagnoses", "auto_apply",
                    "requires_approval", "no_fix_available", "by_strategy"):
            assert key in summary

    def test_by_strategy_is_dict(self, clean_state_after_monitor):
        result = diagnoser_node(clean_state_after_monitor)
        assert isinstance(
            result["diagnosis_report"]["summary"]["by_strategy"], dict
        )


# ─────────────────────────────────────────────────────────────
# Class 4 — Error handling
# ─────────────────────────────────────────────────────────────

class TestDiagnoserNodeErrorHandling:
    """Error scenarios set state['error'] and don't raise."""

    def test_missing_monitor_report_sets_error(self, clean_df, profile):
        # State has no monitor_report key at all
        state = PipelineState(batch=clean_df, profile=profile,
                              batch_id="err_test", diagnosis_report=None,
                              fixer_report=None, healed_df=None,
                              final_report=None, pass_number=1, error=None,
                              log_dir=None, allow_approval_override=False)
        result = diagnoser_node(state)
        assert "error" in result
        assert result["error"] is not None

    def test_none_monitor_report_sets_error(self, clean_df, profile):
        # monitor_report=None means monitor_node hasn't run
        state = make_initial_state(clean_df, profile, batch_id="err_none")
        result = diagnoser_node(state)
        assert "error" in result
        assert result["error"] is not None

    def test_missing_profile_sets_error(self, clean_df, profile):
        state = make_initial_state(clean_df, profile, batch_id="err_profile")
        state.update(monitor_node(state))
        del state["profile"]
        result = diagnoser_node(state)
        assert "error" in result
        assert result["error"] is not None

    def test_error_message_is_string(self, clean_df, profile):
        state = make_initial_state(clean_df, profile, batch_id="err_str")
        # monitor_report is None → triggers ValueError
        result = diagnoser_node(state)
        assert isinstance(result["error"], str)

    def test_error_message_contains_node_name(self, clean_df, profile):
        state = make_initial_state(clean_df, profile, batch_id="err_name")
        result = diagnoser_node(state)
        assert "diagnoser_node" in result["error"]

    def test_prior_error_skips_execution(self, clean_df, profile):
        state = make_initial_state(clean_df, profile, batch_id="skip_test")
        state["error"] = "upstream_failure"
        result = diagnoser_node(state)
        assert result == {}

    def test_prior_error_returns_empty_dict(self, clean_df, profile):
        state = make_initial_state(clean_df, profile)
        state["error"] = "prior_error"
        result = diagnoser_node(state)
        assert result == {}


# ─────────────────────────────────────────────────────────────
# Class 5 — Via 2-node graph (monitor → diagnoser)
# ─────────────────────────────────────────────────────────────

class TestDiagnoserNodeViaGraph:
    """diagnoser_node integrates correctly in a 2-node graph."""

    @pytest.fixture
    def diagnoser_graph(self):
        return make_diagnoser_graph()

    def test_graph_compiles(self):
        g = make_diagnoser_graph()
        assert g is not None

    def test_graph_invoke_returns_dict(self, diagnoser_graph, clean_df, profile):
        state = make_initial_state(clean_df, profile, batch_id="graph_test")
        result = diagnoser_graph.invoke(state)
        assert isinstance(result, dict)

    def test_diagnosis_report_in_final_state(self, diagnoser_graph, clean_df, profile):
        state = make_initial_state(clean_df, profile, batch_id="graph_diag")
        result = diagnoser_graph.invoke(state)
        assert "diagnosis_report" in result
        assert result["diagnosis_report"] is not None

    def test_monitor_report_preserved(self, diagnoser_graph, clean_df, profile):
        state = make_initial_state(clean_df, profile)
        result = diagnoser_graph.invoke(state)
        assert result["monitor_report"] is not None

    def test_profile_preserved(self, diagnoser_graph, clean_df, profile):
        state = make_initial_state(clean_df, profile)
        result = diagnoser_graph.invoke(state)
        assert result["profile"] == profile

    def test_batch_preserved(self, diagnoser_graph, clean_df, profile):
        state = make_initial_state(clean_df, profile)
        result = diagnoser_graph.invoke(state)
        assert isinstance(result["batch"], pd.DataFrame)
        assert len(result["batch"]) == len(clean_df)

    def test_pass_number_preserved(self, diagnoser_graph, clean_df, profile):
        state = make_initial_state(clean_df, profile)
        result = diagnoser_graph.invoke(state)
        assert result["pass_number"] == 1

    def test_clean_batch_zero_diagnoses_via_graph(self, diagnoser_graph, clean_df, profile):
        state = make_initial_state(clean_df, profile, batch_id="graph_clean")
        result = diagnoser_graph.invoke(state)
        assert result["diagnosis_report"]["summary"]["total_diagnoses"] == 0

    def test_broken_batch_diagnoses_via_graph(self, diagnoser_graph, profile):
        df = _make_clean_df()
        df.loc[:20, "fare_amount"] = np.nan
        state = make_initial_state(df, profile, batch_id="graph_broken")
        result = diagnoser_graph.invoke(state)
        assert result["diagnosis_report"]["summary"]["total_diagnoses"] > 0

    def test_batch_id_flows_through(self, diagnoser_graph, clean_df, profile):
        state = make_initial_state(clean_df, profile, batch_id="flow_check")
        result = diagnoser_graph.invoke(state)
        assert result["diagnosis_report"]["batch_id"] == "flow_check"

    def test_no_error_on_clean_via_graph(self, diagnoser_graph, clean_df, profile):
        state = make_initial_state(clean_df, profile)
        result = diagnoser_graph.invoke(state)
        assert result.get("error") is None
