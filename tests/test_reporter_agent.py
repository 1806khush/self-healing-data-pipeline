"""
tests/test_reporter_agent.py

Unit tests for src/agents/reporter_agent.py — the Reporter LangGraph node.

Test plan
─────────
  TestReporterNodeCleanBatch     (10)  — correct report on clean data
  TestReporterNodeBrokenBatch    (10)  — report reflects repairs on broken data
  TestReporterNodeOutputContent  (8)   — section markers, counts, formatting
  TestReporterNodeStateIO        (8)   — only writes final_report
  TestReporterNodeErrorHandling  (8)   — fixer_report=None, prior error, etc.
  TestReporterNodeViaGraph       (10)  — 4-node graph (monitor→diagnoser→fixer→reporter)

Total: 54 tests
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.agents.reporter_agent  import reporter_node, make_reporter_graph
from src.agents.monitor_agent   import monitor_node
from src.agents.diagnoser_agent import diagnoser_node
from src.agents.fixer_agent     import fixer_node
from src.agents.graph_state     import make_initial_state, PipelineState


# ─────────────────────────────────────────────────────────────
# Shared constants & builders
# ─────────────────────────────────────────────────────────────

COLS = ["fare_amount", "trip_distance", "tip_amount", "total_amount", "passenger_count"]


def _make_profile():
    return {
        "dataset": "synthetic_test",
        "schema": {
            "expected_columns": COLS,
            "expected_dtypes":  {c: "float64" for c in COLS},
        },
        "null_thresholds": {"columns": {c: 0.0 for c in COLS}},
        "value_ranges": {"columns": {
            "fare_amount":     {"min": 2.5,  "max": 200.0},
            "trip_distance":   {"min": 0.01, "max": 50.0},
            "tip_amount":      {"min": 0.0,  "max": 100.0},
            "total_amount":    {"min": 2.5,  "max": 300.0},
            "passenger_count": {"min": 1.0,  "max": 6.0},
        }},
        "valid_categories":     {},
        "duplicate_key_fields": [],
    }


def _make_clean_df(n: int = 200) -> "pd.DataFrame":
    rng = np.random.default_rng(42)
    return pd.DataFrame({
        "fare_amount":     rng.uniform(9.0,  19.0, n),
        "trip_distance":   rng.uniform(1.0,   3.0, n),
        "tip_amount":      rng.uniform(0.5,   3.0, n),
        "total_amount":    rng.uniform(16.0, 27.0, n),
        "passenger_count": rng.integers(1, 4, n).astype(float),
    })


def _make_broken_df(n: int = 200) -> "pd.DataFrame":
    df = _make_clean_df(n)
    df.loc[0:19,  "fare_amount"] = np.nan   # 20 nulls
    df.loc[20:29, "fare_amount"] = 999.0    # 10 above-max outliers
    return df


# ─────────────────────────────────────────────────────────────
# Module-level fixtures
# ─────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def profile():
    return _make_profile()


@pytest.fixture(scope="module")
def clean_df():
    return _make_clean_df()


@pytest.fixture(scope="module")
def broken_df():
    return _make_broken_df()


# ─────────────────────────────────────────────────────────────
# Helper: chain all 3 prior nodes
# ─────────────────────────────────────────────────────────────

def _run_pipeline(
    df: "pd.DataFrame",
    profile: dict,
    batch_id: str = "test",
    allow_approval_override: bool = False,
) -> "PipelineState":
    """Chain monitor → diagnoser → fixer without a full graph."""
    state = make_initial_state(
        df, profile,
        batch_id=batch_id,
        allow_approval_override=allow_approval_override,
    )
    state.update(monitor_node(state))
    state.update(diagnoser_node(state))
    state.update(fixer_node(state))
    return state


def _minimal_fixer_report(batch_id: str = "test") -> dict:
    """Minimal valid fixer_report for use in reporter error-handling tests."""
    return {
        "batch_id":       batch_id,
        "timestamp":      "2026-01-01T00:00:00+00:00",
        "halted":         False,
        "halt_reason":    None,
        "repairs":        [],
        "approval_queue": [],
        "summary": {
            "total":            0,
            "applied":          0,
            "skipped_approval": 0,
            "skipped_halt":     0,
            "advisory":         0,
            "failed":           0,
            "columns_repaired": [],
        },
    }


# ═════════════════════════════════════════════════════════════
# 1. Clean batch
# ═════════════════════════════════════════════════════════════

class TestReporterNodeCleanBatch:
    """reporter_node on a clean batch — no repairs, clean summary."""

    @pytest.fixture(autouse=True)
    def _setup(self, clean_df, profile):
        state = _run_pipeline(clean_df, profile, batch_id="clean")
        self.result = reporter_node(state)
        self.report = self.result.get("final_report", "")

    def test_final_report_present(self):
        assert "final_report" in self.result

    def test_final_report_is_str(self):
        assert isinstance(self.report, str)

    def test_final_report_nonempty(self):
        assert len(self.report) > 0

    def test_batch_id_in_report(self):
        assert "clean" in self.report

    def test_pass_number_in_report(self):
        assert "Pass 1" in self.report

    def test_monitor_section_present(self):
        assert "[MONITOR]" in self.report

    def test_diagnoser_section_present(self):
        assert "[DIAGNOSER]" in self.report

    def test_fixer_section_present(self):
        assert "[FIXER]" in self.report

    def test_result_section_present(self):
        assert "[RESULT]" in self.report

    def test_only_final_report_key_written(self):
        assert set(self.result.keys()) == {"final_report"}


# ═════════════════════════════════════════════════════════════
# 2. Broken batch
# ═════════════════════════════════════════════════════════════

class TestReporterNodeBrokenBatch:
    """reporter_node on a batch with nulls and outliers."""

    @pytest.fixture(autouse=True)
    def _setup(self, broken_df, profile):
        state = _run_pipeline(
            broken_df, profile,
            batch_id="broken",
            allow_approval_override=True,
        )
        self.result = reporter_node(state)
        self.report = self.result.get("final_report", "")

    def test_final_report_is_str(self):
        assert isinstance(self.report, str)

    def test_final_report_length(self):
        assert len(self.report) > 100

    def test_batch_id_in_report(self):
        assert "broken" in self.report

    def test_repaired_column_mentioned(self):
        assert "fare_amount" in self.report

    def test_monitor_section(self):
        assert "[MONITOR]" in self.report

    def test_diagnoser_section(self):
        assert "[DIAGNOSER]" in self.report

    def test_fixer_section(self):
        assert "[FIXER]" in self.report

    def test_result_section(self):
        assert "[RESULT]" in self.report

    def test_repair_word_in_report(self):
        assert "repair" in self.report.lower()

    def test_no_error_key(self):
        assert "error" not in self.result


# ═════════════════════════════════════════════════════════════
# 3. Output content
# ═════════════════════════════════════════════════════════════

class TestReporterNodeOutputContent:
    """Report text contains expected counts, sections, and formatting."""

    @pytest.fixture(autouse=True)
    def _setup(self, broken_df, profile):
        self.state = _run_pipeline(
            broken_df, profile,
            batch_id="content_test",
            allow_approval_override=True,
        )
        self.result = reporter_node(self.state)
        self.report = self.result["final_report"]

    def test_total_rows_mentioned(self):
        # 200 rows in broken_df
        assert "200" in self.report

    def test_issue_count_mentioned(self):
        # 2 issues detected (nulls + outliers)
        assert "2" in self.report

    def test_auto_apply_mentioned(self):
        assert "auto-apply" in self.report

    def test_strategies_mentioned(self):
        assert "Strategies:" in self.report

    def test_columns_repaired_line(self):
        assert "Columns repaired:" in self.report

    def test_separator_lines_present(self):
        assert "=" * 10 in self.report

    def test_header_contains_batch_id(self):
        lines = self.report.split("\n")
        header_line = next((l for l in lines if "content_test" in l), None)
        assert header_line is not None

    def test_report_ends_with_separator(self):
        assert self.report.strip().endswith("=" * 60)


# ═════════════════════════════════════════════════════════════
# 4. State I/O
# ═════════════════════════════════════════════════════════════

class TestReporterNodeStateIO:
    """reporter_node writes only final_report."""

    @pytest.fixture(autouse=True)
    def _setup(self, clean_df, profile):
        self.state  = _run_pipeline(clean_df, profile, batch_id="io_test")
        self.result = reporter_node(self.state)

    def test_result_keys(self):
        assert set(self.result.keys()) == {"final_report"}

    def test_batch_not_in_result(self):
        assert "batch" not in self.result

    def test_profile_not_in_result(self):
        assert "profile" not in self.result

    def test_monitor_report_not_in_result(self):
        assert "monitor_report" not in self.result

    def test_diagnosis_report_not_in_result(self):
        assert "diagnosis_report" not in self.result

    def test_fixer_report_not_in_result(self):
        assert "fixer_report" not in self.result

    def test_final_report_is_str(self):
        assert isinstance(self.result["final_report"], str)

    def test_pass_number_reflected_in_report(self, clean_df, profile):
        """pass_number=2 must appear in the report header."""
        state = _run_pipeline(clean_df, profile)
        state["pass_number"] = 2
        result = reporter_node(state)
        assert "Pass 2" in result["final_report"]


# ═════════════════════════════════════════════════════════════
# 5. Error handling
# ═════════════════════════════════════════════════════════════

class TestReporterNodeErrorHandling:
    """Error cases: fixer_report=None, missing key, prior error."""

    def test_none_fixer_report(self, clean_df, profile):
        # make_initial_state sets fixer_report=None
        state = make_initial_state(clean_df, profile)
        result = reporter_node(state)
        assert "error" in result

    def test_missing_fixer_report_key(self, clean_df, profile):
        state = make_initial_state(clean_df, profile)
        del state["fixer_report"]
        result = reporter_node(state)
        assert "error" in result

    def test_error_is_string(self, clean_df, profile):
        state = make_initial_state(clean_df, profile)
        result = reporter_node(state)
        assert isinstance(result.get("error"), str)

    def test_error_starts_with_reporter_node(self, clean_df, profile):
        state = make_initial_state(clean_df, profile)
        result = reporter_node(state)
        assert result.get("error", "").startswith("reporter_node failed:")

    def test_prior_error_returns_empty_dict(self, clean_df, profile):
        state = make_initial_state(clean_df, profile)
        state["error"] = "upstream failure"
        result = reporter_node(state)
        assert result == {}

    def test_prior_error_no_final_report(self, clean_df, profile):
        state = make_initial_state(clean_df, profile)
        state["error"] = "upstream failure"
        result = reporter_node(state)
        assert "final_report" not in result

    def test_reporter_node_never_raises(self, clean_df, profile):
        state = make_initial_state(clean_df, profile)
        try:
            reporter_node(state)
        except Exception as exc:
            pytest.fail(f"reporter_node raised: {exc}")

    def test_none_monitor_report_with_valid_fixer_report(self, clean_df, profile):
        """reporter_node handles None monitor_report gracefully."""
        state = make_initial_state(clean_df, profile, batch_id="partial")
        state["fixer_report"]  = _minimal_fixer_report("partial")
        # monitor_report is already None from make_initial_state
        result = reporter_node(state)
        assert "error" not in result
        assert "final_report" in result
        assert isinstance(result["final_report"], str)


# ═════════════════════════════════════════════════════════════
# 6. Via 4-node graph
# ═════════════════════════════════════════════════════════════

class TestReporterNodeViaGraph:
    """4-node graph: monitor → diagnoser → fixer → reporter."""

    def test_graph_compiles(self):
        assert make_reporter_graph() is not None

    def test_graph_returns_dict(self, clean_df, profile):
        graph  = make_reporter_graph()
        result = graph.invoke(make_initial_state(clean_df, profile, batch_id="gr_c"))
        assert isinstance(result, dict)

    def test_final_report_in_result(self, clean_df, profile):
        graph  = make_reporter_graph()
        result = graph.invoke(make_initial_state(clean_df, profile))
        assert "final_report" in result

    def test_final_report_is_str(self, clean_df, profile):
        graph  = make_reporter_graph()
        result = graph.invoke(make_initial_state(clean_df, profile))
        assert isinstance(result["final_report"], str)

    def test_monitor_report_preserved(self, clean_df, profile):
        graph  = make_reporter_graph()
        result = graph.invoke(make_initial_state(clean_df, profile))
        assert result.get("monitor_report") is not None

    def test_diagnosis_report_preserved(self, clean_df, profile):
        graph  = make_reporter_graph()
        result = graph.invoke(make_initial_state(clean_df, profile))
        assert result.get("diagnosis_report") is not None

    def test_fixer_report_preserved(self, clean_df, profile):
        graph  = make_reporter_graph()
        result = graph.invoke(make_initial_state(clean_df, profile))
        assert result.get("fixer_report") is not None

    def test_healed_df_preserved(self, clean_df, profile):
        graph  = make_reporter_graph()
        result = graph.invoke(make_initial_state(clean_df, profile))
        assert isinstance(result.get("healed_df"), pd.DataFrame)

    def test_clean_batch_clean_outcome(self, clean_df, profile):
        graph  = make_reporter_graph()
        result = graph.invoke(
            make_initial_state(clean_df, profile, batch_id="graph_clean")
        )
        assert "clean" in result["final_report"].lower()

    def test_broken_batch_repair_outcome(self, broken_df, profile):
        graph  = make_reporter_graph()
        result = graph.invoke(
            make_initial_state(
                broken_df, profile,
                batch_id="graph_broken",
                allow_approval_override=True,
            )
        )
        assert "repair" in result["final_report"].lower()
