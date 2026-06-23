"""
tests/test_monitor_agent.py

Day 17 — Tests for src/agents/monitor_agent.py

All tests use a synthetic profile + DataFrame (same pattern as
test_pipeline_iterative.py) so they are deterministic, fast, and free
of advisory-only outliers that would add noise.

Test classes
────────────
TestMonitorNodeCleanBatch     — clean data → no issues, overall_passed=True
TestMonitorNodeBrokenBatch    — injected faults → issues detected per detector
TestMonitorNodeStateIO        — correct state keys read/written; passthrough
TestMonitorNodeErrorHandling  — error field set on bad input; skip on prior error
TestMonitorNodeViaGraph       — single-node graph compiles, runs, correct output
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.agents.monitor_agent import monitor_node, make_monitor_graph
from src.agents.graph_state import make_initial_state, PipelineState


# ─────────────────────────────────────────────────────────────
# Shared test fixtures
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
    """Synthetic DataFrame that passes all profile checks with zero issues."""
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "fare_amount":     rng.uniform(9.0,  19.0, n),
        "trip_distance":   rng.uniform(1.0,   3.0, n),
        "tip_amount":      rng.uniform(0.5,   3.0, n),
        "total_amount":    rng.uniform(16.0, 27.0, n),
        "passenger_count": rng.integers(1, 4, n).astype(float),
    })


@pytest.fixture
def profile():
    return _make_profile()


@pytest.fixture
def clean_df():
    return _make_clean_df()


@pytest.fixture
def clean_state(clean_df, profile):
    return make_initial_state(clean_df, profile, batch_id="test_clean")


# ─────────────────────────────────────────────────────────────
# Class 1 — Clean batch
# ─────────────────────────────────────────────────────────────

class TestMonitorNodeCleanBatch:
    """Clean data → overall_passed=True, zero issues."""

    def test_returns_dict(self, clean_state):
        result = monitor_node(clean_state)
        assert isinstance(result, dict)

    def test_monitor_report_key_present(self, clean_state):
        result = monitor_node(clean_state)
        assert "monitor_report" in result

    def test_overall_passed_true(self, clean_state):
        result = monitor_node(clean_state)
        assert result["monitor_report"]["overall_passed"] is True

    def test_zero_issues(self, clean_state):
        result = monitor_node(clean_state)
        assert result["monitor_report"]["issue_summary"]["total"] == 0

    def test_all_issues_empty(self, clean_state):
        result = monitor_node(clean_state)
        assert result["monitor_report"]["all_issues"] == []

    def test_batch_id_preserved(self, clean_state):
        result = monitor_node(clean_state)
        assert result["monitor_report"]["batch_id"] == "test_clean"

    def test_total_rows_correct(self, clean_df, clean_state):
        result = monitor_node(clean_state)
        assert result["monitor_report"]["total_rows"] == len(clean_df)

    def test_five_detectors_present(self, clean_state):
        result = monitor_node(clean_state)
        detectors = result["monitor_report"]["detectors"]
        for key in ("schema_detection", "null_detection",
                    "type_error_detection", "outlier_detection",
                    "duplicate_detection"):
            assert key in detectors

    def test_no_error_on_clean(self, clean_state):
        result = monitor_node(clean_state)
        assert "error" not in result or result.get("error") is None

    def test_detectors_all_passed(self, clean_state):
        result = monitor_node(clean_state)
        for det in result["monitor_report"]["detectors"].values():
            assert det["passed"] is True


# ─────────────────────────────────────────────────────────────
# Class 2 — Broken batches
# ─────────────────────────────────────────────────────────────

class TestMonitorNodeBrokenBatch:
    """Injected faults are detected correctly."""

    def _state(self, df, profile):
        return make_initial_state(df, profile, batch_id="test_broken")

    def test_null_injection_detected(self, profile):
        df = _make_clean_df()
        # inject 15% nulls into fare_amount
        idx = np.random.default_rng(0).choice(len(df), size=int(0.15 * len(df)),
                                               replace=False)
        df.loc[idx, "fare_amount"] = np.nan
        result = monitor_node(self._state(df, profile))
        null_issues = [i for i in result["monitor_report"]["all_issues"]
                       if i["detector"] == "null_detection"
                       and i["column"] == "fare_amount"]
        assert len(null_issues) > 0

    def test_null_injection_overall_failed(self, profile):
        df = _make_clean_df()
        idx = np.random.default_rng(0).choice(len(df), size=30, replace=False)
        df.loc[idx, "fare_amount"] = np.nan
        result = monitor_node(self._state(df, profile))
        assert result["monitor_report"]["overall_passed"] is False

    def test_null_issue_has_required_fields(self, profile):
        df = _make_clean_df()
        df.loc[:20, "fare_amount"] = np.nan
        result = monitor_node(self._state(df, profile))
        null_issues = [i for i in result["monitor_report"]["all_issues"]
                       if i["detector"] == "null_detection"]
        assert len(null_issues) > 0
        issue = null_issues[0]
        for field in ("detector", "column", "issue_type", "severity",
                      "rows_affected", "pct_affected"):
            assert field in issue, f"Missing field: {field}"

    def test_outlier_below_min_detected(self, profile):
        df = _make_clean_df()
        # inject values below fare_amount min (2.5)
        df.loc[:10, "fare_amount"] = -5.0
        result = monitor_node(self._state(df, profile))
        outlier_issues = [i for i in result["monitor_report"]["all_issues"]
                          if i["detector"] == "outlier_detection"
                          and i["column"] == "fare_amount"]
        assert len(outlier_issues) > 0

    def test_outlier_above_max_detected(self, profile):
        df = _make_clean_df()
        # inject values above fare_amount max (200.0)
        df.loc[:10, "fare_amount"] = 9999.0
        result = monitor_node(self._state(df, profile))
        outlier_issues = [i for i in result["monitor_report"]["all_issues"]
                          if i["detector"] == "outlier_detection"
                          and i["column"] == "fare_amount"]
        assert len(outlier_issues) > 0

    def test_schema_drift_detected(self, profile):
        df = _make_clean_df()
        # rename a column — schema detector should flag it
        df = df.rename(columns={"fare_amount": "fare_amt"})
        result = monitor_node(self._state(df, profile))
        schema_issues = [i for i in result["monitor_report"]["all_issues"]
                         if i["detector"] == "schema_detection"]
        assert len(schema_issues) > 0

    def test_duplicate_rows_detected(self, profile):
        df = _make_clean_df(n=50)
        # append 10 exact duplicate rows
        df = pd.concat([df, df.iloc[:10]], ignore_index=True)
        result = monitor_node(self._state(df, profile))
        dup_issues = [i for i in result["monitor_report"]["all_issues"]
                      if i["detector"] == "duplicate_detection"]
        assert len(dup_issues) > 0

    def test_issue_count_nonzero_on_broken(self, profile):
        df = _make_clean_df()
        df.loc[:20, "fare_amount"] = np.nan
        result = monitor_node(self._state(df, profile))
        assert result["monitor_report"]["issue_summary"]["total"] > 0

    def test_severity_field_valid(self, profile):
        df = _make_clean_df()
        df.loc[:30, "fare_amount"] = np.nan
        result = monitor_node(self._state(df, profile))
        valid_severities = {"critical", "high", "medium", "low"}
        for issue in result["monitor_report"]["all_issues"]:
            assert issue["severity"] in valid_severities

    def test_multiple_fault_types_all_detected(self, profile):
        df = _make_clean_df()
        # nulls + outlier simultaneously
        df.loc[:10, "fare_amount"] = np.nan
        df.loc[11:15, "trip_distance"] = -999.0
        result = monitor_node(self._state(df, profile))
        detectors_with_issues = {
            i["detector"] for i in result["monitor_report"]["all_issues"]
        }
        assert "null_detection" in detectors_with_issues
        assert "outlier_detection" in detectors_with_issues


# ─────────────────────────────────────────────────────────────
# Class 3 — State I/O and passthrough
# ─────────────────────────────────────────────────────────────

class TestMonitorNodeStateIO:
    """monitor_node reads the right keys and doesn't touch others."""

    def test_only_writes_monitor_report_on_success(self, clean_state):
        result = monitor_node(clean_state)
        # monitor_node should write only monitor_report (and optionally error=None)
        assert "monitor_report" in result
        for unexpected in ("diagnosis_report", "fixer_report",
                           "healed_df", "final_report"):
            assert unexpected not in result

    def test_uses_healed_df_when_available(self, clean_df, profile):
        # healed_df takes priority over batch on pass 2+
        # Use a different (also clean) df as healed_df
        healed = _make_clean_df(n=50, seed=99)
        state = make_initial_state(clean_df, profile, batch_id="pass2")
        state["healed_df"] = healed
        result = monitor_node(state)
        # Should run on healed_df (50 rows), not batch (200 rows)
        assert result["monitor_report"]["total_rows"] == 50

    def test_uses_batch_when_healed_df_none(self, clean_df, clean_state):
        result = monitor_node(clean_state)
        assert result["monitor_report"]["total_rows"] == len(clean_df)

    def test_auto_generates_batch_id_when_missing(self, clean_df, profile):
        state = make_initial_state(clean_df, profile)
        # Remove batch_id to test auto-generation
        del state["batch_id"]
        result = monitor_node(state)
        bid = result["monitor_report"]["batch_id"]
        assert bid.startswith("batch_")

    def test_pass_number_not_written(self, clean_state):
        result = monitor_node(clean_state)
        assert "pass_number" not in result

    def test_profile_not_written_back(self, clean_state):
        result = monitor_node(clean_state)
        assert "profile" not in result

    def test_batch_not_written_back(self, clean_state):
        result = monitor_node(clean_state)
        assert "batch" not in result

    def test_by_detector_summary_has_five_entries(self, clean_state):
        result = monitor_node(clean_state)
        by_det = result["monitor_report"]["issue_summary"]["by_detector"]
        assert len(by_det) == 5

    def test_report_has_timestamp(self, clean_state):
        result = monitor_node(clean_state)
        assert "timestamp" in result["monitor_report"]


# ─────────────────────────────────────────────────────────────
# Class 4 — Error handling
# ─────────────────────────────────────────────────────────────

class TestMonitorNodeErrorHandling:
    """Error scenarios set state['error'] and don't raise."""

    def test_missing_batch_sets_error(self, profile):
        # Don't include 'batch' — monitor_node must catch the KeyError
        state = PipelineState(profile=profile, batch_id="err_test",
                              monitor_report=None, diagnosis_report=None,
                              fixer_report=None, healed_df=None,
                              final_report=None, pass_number=1, error=None,
                              log_dir=None, allow_approval_override=False)
        result = monitor_node(state)
        assert "error" in result
        assert result["error"] is not None

    def test_missing_profile_sets_error(self, clean_df):
        # Don't include 'profile' — monitor_node must catch the KeyError
        state = PipelineState(batch=clean_df, batch_id="err_test",
                              monitor_report=None, diagnosis_report=None,
                              fixer_report=None, healed_df=None,
                              final_report=None, pass_number=1, error=None,
                              log_dir=None, allow_approval_override=False)
        result = monitor_node(state)
        assert "error" in result
        assert result["error"] is not None

    def test_error_message_is_string(self, clean_df):
        # Don't include 'profile' — monitor_node must catch the KeyError
        state = PipelineState(batch=clean_df, batch_id="err_test",
                              monitor_report=None, diagnosis_report=None,
                              fixer_report=None, healed_df=None,
                              final_report=None, pass_number=1, error=None,
                              log_dir=None, allow_approval_override=False)
        result = monitor_node(state)
        assert isinstance(result["error"], str)

    def test_prior_error_skips_execution(self, clean_df, profile):
        state = make_initial_state(clean_df, profile, batch_id="skip_test")
        state["error"] = "upstream_failure"
        result = monitor_node(state)
        # Should return empty dict — nothing written
        assert result == {}

    def test_prior_error_does_not_overwrite_error(self, clean_df, profile):
        state = make_initial_state(clean_df, profile)
        state["error"] = "prior_error"
        result = monitor_node(state)
        assert result == {}


# ─────────────────────────────────────────────────────────────
# Class 5 — Via single-node graph
# ─────────────────────────────────────────────────────────────

class TestMonitorNodeViaGraph:
    """monitor_node integrates correctly when invoked through LangGraph."""

    @pytest.fixture
    def monitor_graph(self):
        return make_monitor_graph()

    def test_graph_compiles(self):
        g = make_monitor_graph()
        assert g is not None

    def test_graph_invoke_returns_dict(self, monitor_graph, clean_state):
        result = monitor_graph.invoke(clean_state)
        assert isinstance(result, dict)

    def test_monitor_report_in_final_state(self, monitor_graph, clean_state):
        result = monitor_graph.invoke(clean_state)
        assert "monitor_report" in result
        assert result["monitor_report"] is not None

    def test_batch_preserved_in_final_state(self, monitor_graph, clean_state,
                                             clean_df):
        result = monitor_graph.invoke(clean_state)
        assert isinstance(result["batch"], pd.DataFrame)
        assert len(result["batch"]) == len(clean_df)

    def test_profile_preserved_in_final_state(self, monitor_graph, clean_state,
                                               profile):
        result = monitor_graph.invoke(clean_state)
        assert result["profile"] == profile

    def test_pass_number_preserved(self, monitor_graph, clean_state):
        result = monitor_graph.invoke(clean_state)
        assert result["pass_number"] == 1

    def test_clean_batch_overall_passed(self, monitor_graph, clean_state):
        result = monitor_graph.invoke(clean_state)
        assert result["monitor_report"]["overall_passed"] is True

    def test_broken_batch_issues_detected(self, monitor_graph, profile):
        df = _make_clean_df()
        df.loc[:20, "fare_amount"] = np.nan
        state = make_initial_state(df, profile, batch_id="broken_via_graph")
        result = monitor_graph.invoke(state)
        assert result["monitor_report"]["issue_summary"]["total"] > 0

    def test_batch_id_flows_through(self, monitor_graph, clean_df, profile):
        state = make_initial_state(clean_df, profile, batch_id="flow_check")
        result = monitor_graph.invoke(state)
        assert result["monitor_report"]["batch_id"] == "flow_check"

    def test_no_error_on_clean_batch_via_graph(self, monitor_graph, clean_state):
        result = monitor_graph.invoke(clean_state)
        assert result.get("error") is None
