"""
tests/test_orchestrator_agent.py

Day 21 — Orchestrator Agent test suite

Tests orchestrator_node (pass_number increment), should_continue (conditional
edge router), is_converged (pure convergence logic), and the full iterative
5-node graph (make_orchestrator_graph).

Test classes
────────────
TestOrchestratorNode      (8)  — direct node: increments pass_number, error guard
TestShouldContinue        (8)  — edge router: "end" vs "continue" logic
TestIsConverged           (6)  — pure convergence: applied, pass limit, None guard
TestIterativeGraphClean   (10) — 1-pass convergence on a clean batch
TestIterativeGraphBroken  (10) — 2-pass convergence on a broken batch
TestIterativeGraphSafety  (4)  — MAX_PASSES constant, clean pass count check

Total: 46 tests
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.agents.graph_state        import make_initial_state, PipelineState
from src.agents.monitor_agent      import monitor_node
from src.agents.diagnoser_agent    import diagnoser_node
from src.agents.fixer_agent        import fixer_node
from src.agents.reporter_agent     import reporter_node
from src.agents.orchestrator       import is_converged, MAX_PASSES
from src.agents.orchestrator_agent import (
    orchestrator_node,
    should_continue,
    make_orchestrator_graph,
)


# ─────────────────────────────────────────────────────────────
# Shared fixtures
# ─────────────────────────────────────────────────────────────

COLS = ["fare_amount", "trip_distance", "tip_amount", "total_amount", "passenger_count"]


def _make_profile(cols=None) -> dict:
    """Correct profile structure matching what the real profiler produces."""
    c = cols or COLS
    return {
        "dataset": "synthetic_test",
        "schema": {
            "expected_columns": c,
            "expected_dtypes":  {col: "float64" for col in c},
        },
        "null_thresholds": {"columns": {col: 0.0 for col in c}},
        "value_ranges": {
            "columns": {
                "fare_amount":     {"min": 2.5,   "max": 200.0},
                "trip_distance":   {"min": 0.01,  "max": 50.0},
                "tip_amount":      {"min": 0.0,   "max": 100.0},
                "total_amount":    {"min": 2.5,   "max": 300.0},
                "passenger_count": {"min": 1.0,   "max": 6.0},
            }
        },
        "valid_categories":     {},
        "duplicate_key_fields": [],
    }


def _make_clean_df(n: int = 200) -> pd.DataFrame:
    """DataFrame with zero issues (no nulls, all values in range)."""
    rng = np.random.default_rng(0)
    return pd.DataFrame({
        "fare_amount":     rng.uniform(5.0,  50.0,  n),
        "trip_distance":   rng.uniform(0.5,  20.0,  n),
        "tip_amount":      rng.uniform(0.0,  20.0,  n),
        "total_amount":    rng.uniform(5.0, 100.0,  n),
        "passenger_count": rng.integers(1, 7, n).astype(float),
    })


def _make_broken_df(n: int = 200) -> pd.DataFrame:
    """
    DataFrame with two fixable issues:
      • 20 NaN values in fare_amount  → impute_median (HIGH, auto-apply)
      • 10 above-max values in trip_distance (999.0) → clamp_to_max
    """
    df = _make_clean_df(n)
    df.loc[:19,  "fare_amount"]   = np.nan   # 20 nulls
    df.loc[20:29, "trip_distance"] = 999.0   # 10 outliers (above max=50)
    return df


def _run_full_pipeline(df: pd.DataFrame, allow_override: bool = True) -> dict:
    """Run all 4 prior nodes in sequence; return accumulated state."""
    state = make_initial_state(df, _make_profile(), allow_approval_override=allow_override)
    state.update(monitor_node(state))
    state.update(diagnoser_node(state))
    state.update(fixer_node(state))
    state.update(reporter_node(state))
    return state


def _make_fixer_report(applied: int = 0, skipped: int = 0) -> dict:
    """Minimal valid fixer_report for unit-testing orchestrator logic."""
    return {
        "halted":      False,
        "halt_reason": None,
        "summary": {
            "applied":           applied,
            "skipped_approval":  skipped,
            "advisory":          0,
            "failed":            0,
            "columns_repaired":  [],
        },
        "repairs":          [],
        "approval_queue":   [],
        "advisories":       [],
    }


# ─────────────────────────────────────────────────────────────
# TestOrchestratorNode
# ─────────────────────────────────────────────────────────────

class TestOrchestratorNode:
    """orchestrator_node increments pass_number; skips on prior error."""

    def _state(self, pass_number: int = 1, error=None) -> dict:
        base = make_initial_state(_make_clean_df(), _make_profile())
        base["pass_number"] = pass_number
        if error:
            base["error"] = error
        return base

    def test_increments_from_1_to_2(self):
        result = orchestrator_node(self._state(pass_number=1))
        assert result["pass_number"] == 2

    def test_increments_from_5_to_6(self):
        result = orchestrator_node(self._state(pass_number=5))
        assert result["pass_number"] == 6

    def test_returns_only_pass_number_key(self):
        result = orchestrator_node(self._state(pass_number=1))
        assert set(result.keys()) == {"pass_number"}

    def test_no_error_key_in_result(self):
        result = orchestrator_node(self._state(pass_number=1))
        assert "error" not in result

    def test_prior_error_returns_empty_dict(self):
        result = orchestrator_node(self._state(error="something failed"))
        assert result == {}

    def test_prior_error_no_pass_number(self):
        result = orchestrator_node(self._state(error="upstream error"))
        assert "pass_number" not in result

    def test_missing_pass_number_defaults_to_1(self):
        state = make_initial_state(_make_clean_df(), _make_profile())
        state.pop("pass_number", None)
        result = orchestrator_node(state)
        assert result["pass_number"] == 2

    def test_does_not_raise(self):
        state = make_initial_state(_make_clean_df(), _make_profile())
        try:
            orchestrator_node(state)
        except Exception as exc:
            pytest.fail(f"orchestrator_node raised unexpectedly: {exc}")


# ─────────────────────────────────────────────────────────────
# TestShouldContinue
# ─────────────────────────────────────────────────────────────

class TestShouldContinue:
    """should_continue returns 'end' or 'continue' per convergence logic."""

    def _state(self, fixer_report=None, pass_number: int = 2, error=None) -> dict:
        base = make_initial_state(_make_clean_df(), _make_profile())
        base["fixer_report"] = fixer_report
        base["pass_number"]  = pass_number   # as if orchestrator already incremented
        if error:
            base["error"] = error
        return base

    def test_applied_zero_returns_end(self):
        state = self._state(_make_fixer_report(applied=0), pass_number=2)
        assert should_continue(state) == "end"

    def test_applied_nonzero_within_limit_returns_continue(self):
        state = self._state(_make_fixer_report(applied=2), pass_number=2)
        assert should_continue(state) == "continue"

    def test_error_in_state_returns_end(self):
        state = self._state(_make_fixer_report(applied=5), pass_number=2,
                            error="fixer_node failed: boom")
        assert should_continue(state) == "end"

    def test_exceeded_max_passes_returns_end(self):
        state = self._state(_make_fixer_report(applied=3), pass_number=MAX_PASSES + 1)
        assert should_continue(state) == "end"

    def test_fixer_report_none_returns_end(self):
        state = self._state(fixer_report=None, pass_number=2)
        assert should_continue(state) == "end"

    def test_at_max_passes_limit_returns_continue(self):
        # pass_number == MAX_PASSES means we're about to start pass MAX_PASSES
        # not yet exceeded → "continue"
        state = self._state(_make_fixer_report(applied=1), pass_number=MAX_PASSES)
        assert should_continue(state) == "continue"

    def test_one_above_max_passes_returns_end(self):
        state = self._state(_make_fixer_report(applied=1), pass_number=MAX_PASSES + 1)
        assert should_continue(state) == "end"

    def test_applied_zero_and_above_max_both_satisfied(self):
        # Both conditions true — still "end"
        state = self._state(_make_fixer_report(applied=0), pass_number=MAX_PASSES + 5)
        assert should_continue(state) == "end"


# ─────────────────────────────────────────────────────────────
# TestIsConverged
# ─────────────────────────────────────────────────────────────

class TestIsConverged:
    """is_converged() pure-logic tests — no LangGraph dependency."""

    def test_none_fixer_report_is_converged(self):
        assert is_converged(None, next_pass_number=1) is True

    def test_applied_zero_is_converged(self):
        report = _make_fixer_report(applied=0)
        assert is_converged(report, next_pass_number=2) is True

    def test_applied_nonzero_within_limit_not_converged(self):
        report = _make_fixer_report(applied=2)
        assert is_converged(report, next_pass_number=2) is False

    def test_exceeded_max_passes_is_converged(self):
        report = _make_fixer_report(applied=5)
        assert is_converged(report, next_pass_number=MAX_PASSES + 1) is True

    def test_exactly_at_max_passes_not_converged(self):
        # next_pass_number == MAX_PASSES means we haven't exceeded it yet
        report = _make_fixer_report(applied=1)
        assert is_converged(report, next_pass_number=MAX_PASSES) is False

    def test_one_above_max_passes_is_converged(self):
        report = _make_fixer_report(applied=1)
        assert is_converged(report, next_pass_number=MAX_PASSES + 1) is True


# ─────────────────────────────────────────────────────────────
# TestIterativeGraphClean
# ─────────────────────────────────────────────────────────────

class TestIterativeGraphClean:
    """
    Full iterative graph on a clean batch — should converge in exactly 1 pass.
    pass_number in final state should be 2 (incremented once by orchestrator).
    """

    @pytest.fixture(scope="class")
    def result(self):
        graph = make_orchestrator_graph()
        state = make_initial_state(
            _make_clean_df(),
            _make_profile(),
            batch_id="clean_test",
            allow_approval_override=True,
        )
        return graph.invoke(state)

    def test_graph_compiles(self):
        graph = make_orchestrator_graph()
        assert graph is not None

    def test_returns_dict(self, result):
        assert isinstance(result, dict)

    def test_no_error(self, result):
        assert result.get("error") is None

    def test_converges_in_one_pass(self, result):
        # orchestrator incremented from 1 to 2, then "end" — so pass_number == 2
        assert result["pass_number"] == 2

    def test_applied_zero_in_final_fixer_report(self, result):
        applied = result["fixer_report"]["summary"]["applied"]
        assert applied == 0

    def test_final_report_present(self, result):
        assert "final_report" in result

    def test_final_report_is_str(self, result):
        assert isinstance(result["final_report"], str)

    def test_clean_outcome_in_report(self, result):
        assert "clean" in result["final_report"].lower()

    def test_healed_df_in_result(self, result):
        assert result.get("healed_df") is not None

    def test_batch_preserved(self, result):
        assert result.get("batch") is not None


# ─────────────────────────────────────────────────────────────
# TestIterativeGraphBroken
# ─────────────────────────────────────────────────────────────

class TestIterativeGraphBroken:
    """
    Full iterative graph on a broken batch — should converge in exactly 2 passes.
    pass_number in final state should be 3.

    Pass 1: detect 2 issues (20 nulls + 10 outliers), apply 2 fixes.
    Pass 2: detect 0 issues on healed_df, apply 0 fixes → converge.
    """

    @pytest.fixture(scope="class")
    def result(self):
        graph = make_orchestrator_graph()
        state = make_initial_state(
            _make_broken_df(),
            _make_profile(),
            batch_id="broken_test",
            allow_approval_override=True,
        )
        return graph.invoke(state)

    def test_converges_in_two_passes(self, result):
        # 2 passes → orchestrator incremented twice (1→2, 2→3)
        assert result["pass_number"] == 3

    def test_final_applied_zero(self, result):
        applied = result["fixer_report"]["summary"]["applied"]
        assert applied == 0

    def test_healed_df_no_nulls(self, result):
        assert result["healed_df"]["fare_amount"].isna().sum() == 0

    def test_healed_df_no_above_max(self, result):
        assert (result["healed_df"]["trip_distance"] > 50.0).sum() == 0

    def test_no_error(self, result):
        assert result.get("error") is None

    def test_final_report_is_str(self, result):
        assert isinstance(result["final_report"], str)

    def test_monitor_report_in_result(self, result):
        assert result.get("monitor_report") is not None

    def test_fixer_report_in_result(self, result):
        assert result.get("fixer_report") is not None

    def test_diagnosis_report_in_result(self, result):
        assert result.get("diagnosis_report") is not None

    def test_batch_preserved(self, result):
        # Original batch still available (20 nulls intact in fare_amount)
        assert result["batch"]["fare_amount"].isna().sum() == 20


# ─────────────────────────────────────────────────────────────
# TestIterativeGraphSafety
# ─────────────────────────────────────────────────────────────

class TestIterativeGraphSafety:
    """MAX_PASSES constant and basic safety checks."""

    def test_max_passes_constant_exists(self):
        assert MAX_PASSES is not None

    def test_max_passes_is_reasonable(self):
        assert MAX_PASSES >= 5

    def test_clean_one_pass_pass_number(self):
        graph = make_orchestrator_graph()
        state = make_initial_state(_make_clean_df(), _make_profile(),
                                   allow_approval_override=True)
        result = graph.invoke(state)
        # Clean batch → 1 pass → pass_number == 2
        assert result["pass_number"] == 2

    def test_broken_two_pass_pass_number(self):
        graph = make_orchestrator_graph()
        state = make_initial_state(_make_broken_df(), _make_profile(),
                                   allow_approval_override=True)
        result = graph.invoke(state)
        # Broken batch → 2 passes → pass_number == 3
        assert result["pass_number"] == 3
