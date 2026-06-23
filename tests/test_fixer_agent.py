"""
tests/test_fixer_agent.py

Unit tests for src/agents/fixer_agent.py — the Fixer LangGraph node.

Test plan
─────────
  TestFixerNodeCleanBatch        (10)  — no repairs on a clean batch
  TestFixerNodeBrokenBatch       (12)  — repairs applied on nulls + outliers
  TestFixerNodeApprovalGate      (10)  — approval gate with/without override
  TestFixerNodeStateIO           (8)   — only writes fixer_report + healed_df
  TestFixerNodeErrorHandling     (8)   — missing keys, None values, prior error
  TestFixerNodeViaGraph          (10)  — 3-node graph (monitor → diagnoser → fixer)

Total: 58 tests
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.agents.fixer_agent     import fixer_node, make_fixer_graph
from src.agents.monitor_agent   import monitor_node
from src.agents.diagnoser_agent import diagnoser_node
from src.agents.graph_state     import make_initial_state, PipelineState


# ─────────────────────────────────────────────────────────────
# Shared constants
# ─────────────────────────────────────────────────────────────

COLS = ["fare_amount", "trip_distance", "tip_amount", "total_amount", "passenger_count"]


# ─────────────────────────────────────────────────────────────
# Helper builders (module-level so helpers can use them too)
# ─────────────────────────────────────────────────────────────

def _make_profile(cols=None) -> dict:
    """Minimal synthetic profile — no statistics, no key-dup fields."""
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


def _make_clean_df(n: int = 200, seed: int = 42) -> "pd.DataFrame":
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "fare_amount":     rng.uniform(9.0,  19.0, n),
        "trip_distance":   rng.uniform(1.0,   3.0, n),
        "tip_amount":      rng.uniform(0.5,   3.0, n),
        "total_amount":    rng.uniform(16.0, 27.0, n),
        "passenger_count": rng.integers(1, 4, n).astype(float),
    })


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
def broken_df(clean_df):
    """200-row DataFrame: 20 nulls + 10 above-max outliers in fare_amount."""
    df = clean_df.copy()
    df.loc[0:19,  "fare_amount"] = np.nan    # 20 null values
    df.loc[20:29, "fare_amount"] = 999.0     # 10 values above max (200.0)
    return df


# ─────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────

def _run_monitor_diagnoser(
    df: "pd.DataFrame",
    profile: dict,
    batch_id: str = "test",
    allow_approval_override: bool = False,
) -> "PipelineState":
    """Chain monitor + diagnoser without a full graph."""
    state = make_initial_state(
        df, profile,
        batch_id=batch_id,
        allow_approval_override=allow_approval_override,
    )
    state.update(monitor_node(state))
    state.update(diagnoser_node(state))
    return state


def _make_held_diagnosis_report(batch_id: str = "held_test") -> dict:
    """Diagnosis with one requires_approval=True item (drop_rows on fare_amount)."""
    held = {
        "issue_index":          0,
        "detector":             "null_detector",
        "column":               "fare_amount",
        "issue_type":           "null_values",
        "severity":             "HIGH",
        "root_cause":           "Test null values",
        "fix_strategy":         "drop_rows",
        "fix_params":           {"column": "fare_amount", "condition": "is_null"},
        "confidence":           0.70,
        "confidence_breakdown": {},
        "confidence_reasoning": "Low confidence test",
        "requires_approval":    True,
        "notes":                "Held for approval",
    }
    return {
        "batch_id":     batch_id,
        "timestamp":    "2026-01-01T00:00:00+00:00",
        "total_issues": 1,
        "diagnoses":    [held],
        "action_plan":  [held],
        "summary": {
            "total_diagnoses":   1,
            "auto_apply":        0,
            "requires_approval": 1,
            "no_fix_available":  0,
            "by_strategy":       {"drop_rows": 1},
        },
    }


def _make_impute_diagnosis_report(batch_id: str = "impute_test") -> dict:
    """Diagnosis with one auto-apply impute_median item on fare_amount."""
    auto = {
        "issue_index":          0,
        "detector":             "null_detector",
        "column":               "fare_amount",
        "issue_type":           "null_values",
        "severity":             "HIGH",
        "root_cause":           "Test null values",
        "fix_strategy":         "impute_median",
        "fix_params":           {"column": "fare_amount"},
        "confidence":           0.92,
        "confidence_breakdown": {},
        "confidence_reasoning": "High confidence test",
        "requires_approval":    False,
        "notes":                "Impute median",
    }
    return {
        "batch_id":     batch_id,
        "timestamp":    "2026-01-01T00:00:00+00:00",
        "total_issues": 1,
        "diagnoses":    [auto],
        "action_plan":  [auto],
        "summary": {
            "total_diagnoses":   1,
            "auto_apply":        1,
            "requires_approval": 0,
            "no_fix_available":  0,
            "by_strategy":       {"impute_median": 1},
        },
    }


# ═════════════════════════════════════════════════════════════
# 1. Clean batch
# ═════════════════════════════════════════════════════════════

class TestFixerNodeCleanBatch:
    """fixer_node on a clean batch — no issues, no repairs."""

    @pytest.fixture(autouse=True)
    def _setup(self, clean_df, profile):
        state = _run_monitor_diagnoser(clean_df, profile, batch_id="clean")
        self.result = fixer_node(state)

    def test_fixer_report_present(self):
        assert "fixer_report" in self.result

    def test_healed_df_present(self):
        assert "healed_df" in self.result

    def test_summary_applied_zero(self):
        assert self.result["fixer_report"]["summary"]["applied"] == 0

    def test_healed_df_is_dataframe(self):
        assert isinstance(self.result["healed_df"], pd.DataFrame)

    def test_healed_df_shape_unchanged(self, clean_df):
        assert self.result["healed_df"].shape == clean_df.shape

    def test_no_error(self):
        assert "error" not in self.result

    def test_fixer_report_has_batch_id(self):
        assert "batch_id" in self.result["fixer_report"]

    def test_fixer_report_has_timestamp(self):
        assert "timestamp" in self.result["fixer_report"]

    def test_fixer_report_not_halted(self):
        assert self.result["fixer_report"]["halted"] is False

    def test_only_writes_two_keys(self):
        assert set(self.result.keys()) == {"fixer_report", "healed_df"}


# ═════════════════════════════════════════════════════════════
# 2. Broken batch
# ═════════════════════════════════════════════════════════════

class TestFixerNodeBrokenBatch:
    """fixer_node on a batch with nulls and above-max outliers."""

    @pytest.fixture(autouse=True)
    def _setup(self, broken_df, profile):
        state = _run_monitor_diagnoser(
            broken_df, profile,
            batch_id="broken",
            allow_approval_override=True,   # force all repairs to apply
        )
        self.initial_df = broken_df
        self.result     = fixer_node(state)
        self.report     = self.result["fixer_report"]
        self.healed     = self.result["healed_df"]

    def test_some_repairs_applied(self):
        assert self.report["summary"]["applied"] > 0

    def test_healed_df_is_dataframe(self):
        assert isinstance(self.healed, pd.DataFrame)

    def test_columns_repaired_nonempty(self):
        assert len(self.report["summary"]["columns_repaired"]) > 0

    def test_repairs_list_nonempty(self):
        assert len(self.report["repairs"]) > 0

    def test_repair_status_applied_in_list(self):
        statuses = {r["status"] for r in self.report["repairs"]}
        assert "applied" in statuses

    def test_healed_df_nulls_reduced(self):
        before = int(self.initial_df["fare_amount"].isna().sum())
        after  = int(self.healed["fare_amount"].isna().sum())
        assert after < before

    def test_fixer_report_batch_id(self):
        assert self.report["batch_id"] == "broken"

    def test_fixer_report_not_halted(self):
        assert self.report["halted"] is False

    def test_repair_rows_affected(self):
        applied = [r for r in self.report["repairs"] if r["status"] == "applied"]
        assert any(r["rows_affected"] > 0 for r in applied)

    def test_approval_queue_empty_on_override(self):
        # allow_approval_override=True → nothing added to approval_queue
        assert self.report["approval_queue"] == []

    def test_summary_fields_present(self):
        s = self.report["summary"]
        for key in ("total", "applied", "skipped_approval",
                    "advisory", "failed", "columns_repaired"):
            assert key in s, f"Missing summary key: {key}"

    def test_healed_df_outliers_clamped(self):
        # above-max values (999.0) must be clamped to 200.0
        assert int((self.healed["fare_amount"] > 200.0).sum()) == 0


# ═════════════════════════════════════════════════════════════
# 3. Approval gate
# ═════════════════════════════════════════════════════════════

class TestFixerNodeApprovalGate:
    """Approval gate: requires_approval items are held or applied based on override."""

    @pytest.fixture
    def df_with_nulls(self, clean_df):
        """DataFrame with 5 nulls in fare_amount — needed for drop_rows test."""
        df = clean_df.copy()
        df.loc[0:4, "fare_amount"] = np.nan
        return df

    def test_held_item_in_approval_queue_without_override(self, df_with_nulls, profile):
        state = make_initial_state(
            df_with_nulls, profile,
            batch_id="held",
            allow_approval_override=False,
        )
        state["diagnosis_report"] = _make_held_diagnosis_report("held")
        result = fixer_node(state)
        assert len(result["fixer_report"]["approval_queue"]) == 1

    def test_held_item_status_skipped_approval(self, df_with_nulls, profile):
        state = make_initial_state(df_with_nulls, profile, allow_approval_override=False)
        state["diagnosis_report"] = _make_held_diagnosis_report()
        result = fixer_node(state)
        statuses = {r["status"] for r in result["fixer_report"]["repairs"]}
        assert "skipped_approval" in statuses

    def test_summary_skipped_approval_nonzero(self, df_with_nulls, profile):
        state = make_initial_state(df_with_nulls, profile, allow_approval_override=False)
        state["diagnosis_report"] = _make_held_diagnosis_report()
        result = fixer_node(state)
        assert result["fixer_report"]["summary"]["skipped_approval"] == 1

    def test_summary_applied_zero_without_override(self, df_with_nulls, profile):
        state = make_initial_state(df_with_nulls, profile, allow_approval_override=False)
        state["diagnosis_report"] = _make_held_diagnosis_report()
        result = fixer_node(state)
        assert result["fixer_report"]["summary"]["applied"] == 0

    def test_healed_df_unchanged_without_override(self, df_with_nulls, profile):
        state = make_initial_state(df_with_nulls, profile, allow_approval_override=False)
        state["diagnosis_report"] = _make_held_diagnosis_report()
        result = fixer_node(state)
        # no rows dropped (fix was held), shape unchanged
        assert result["healed_df"].shape == df_with_nulls.shape

    def test_approval_queue_empty_with_override(self, df_with_nulls, profile):
        state = make_initial_state(df_with_nulls, profile, allow_approval_override=True)
        state["diagnosis_report"] = _make_held_diagnosis_report()
        result = fixer_node(state)
        assert result["fixer_report"]["approval_queue"] == []

    def test_applied_with_override(self, df_with_nulls, profile):
        state = make_initial_state(df_with_nulls, profile, allow_approval_override=True)
        state["diagnosis_report"] = _make_held_diagnosis_report()
        result = fixer_node(state)
        assert result["fixer_report"]["summary"]["applied"] == 1

    def test_skipped_approval_zero_with_override(self, df_with_nulls, profile):
        state = make_initial_state(df_with_nulls, profile, allow_approval_override=True)
        state["diagnosis_report"] = _make_held_diagnosis_report()
        result = fixer_node(state)
        assert result["fixer_report"]["summary"]["skipped_approval"] == 0

    def test_override_flag_from_state_false(self, df_with_nulls, profile):
        """allow_approval_override=False in state → item held."""
        state = make_initial_state(df_with_nulls, profile, allow_approval_override=False)
        state["diagnosis_report"] = _make_held_diagnosis_report()
        result = fixer_node(state)
        assert result["fixer_report"]["summary"]["skipped_approval"] == 1

    def test_approval_queue_item_structure(self, df_with_nulls, profile):
        state = make_initial_state(df_with_nulls, profile, allow_approval_override=False)
        state["diagnosis_report"] = _make_held_diagnosis_report()
        result = fixer_node(state)
        queue = result["fixer_report"]["approval_queue"]
        assert len(queue) == 1
        item = queue[0]
        for field in ("fix_strategy", "fix_params", "requires_approval", "confidence"):
            assert field in item, f"Missing queue item field: {field}"


# ═════════════════════════════════════════════════════════════
# 4. State I/O
# ═════════════════════════════════════════════════════════════

class TestFixerNodeStateIO:
    """fixer_node writes only fixer_report and healed_df."""

    @pytest.fixture(autouse=True)
    def _setup(self, clean_df, profile):
        self.state  = _run_monitor_diagnoser(clean_df, profile, batch_id="io_test")
        self.result = fixer_node(self.state)

    def test_result_keys(self):
        assert set(self.result.keys()) == {"fixer_report", "healed_df"}

    def test_batch_not_in_result(self):
        assert "batch" not in self.result

    def test_profile_not_in_result(self):
        assert "profile" not in self.result

    def test_batch_id_not_in_result(self):
        assert "batch_id" not in self.result

    def test_monitor_report_not_in_result(self):
        assert "monitor_report" not in self.result

    def test_diagnosis_report_not_in_result(self):
        assert "diagnosis_report" not in self.result

    def test_fixer_report_batch_id_matches_diagnosis(self):
        diag_bid  = self.state["diagnosis_report"]["batch_id"]
        fixer_bid = self.result["fixer_report"]["batch_id"]
        assert fixer_bid == diag_bid

    def test_healed_df_uses_healed_df_when_available(self, profile):
        """Pass 2+: fixer_node should operate on state['healed_df'], not state['batch']."""
        batch_df = _make_clean_df(n=30)
        healed_with_nulls = batch_df.copy()
        healed_with_nulls.loc[0:4, "fare_amount"] = np.nan  # 5 nulls

        state = make_initial_state(batch_df, profile, batch_id="pass2_test")
        state["healed_df"]        = healed_with_nulls
        state["diagnosis_report"] = _make_impute_diagnosis_report("pass2_test")

        result = fixer_node(state)
        before = int(healed_with_nulls["fare_amount"].isna().sum())
        after  = int(result["healed_df"]["fare_amount"].isna().sum())
        assert after < before, (
            f"Expected nulls to decrease (before={before}, after={after}); "
            "fixer_node should have used healed_df, not batch"
        )


# ═════════════════════════════════════════════════════════════
# 5. Error handling
# ═════════════════════════════════════════════════════════════

class TestFixerNodeErrorHandling:
    """Error cases: missing keys, None values, prior error."""

    def test_missing_diagnosis_report_key(self, clean_df, profile):
        state = make_initial_state(clean_df, profile, batch_id="err")
        del state["diagnosis_report"]   # remove the key entirely → KeyError
        result = fixer_node(state)
        assert "error" in result

    def test_none_diagnosis_report(self, clean_df, profile):
        # make_initial_state already sets diagnosis_report=None
        state = make_initial_state(clean_df, profile)
        result = fixer_node(state)
        assert "error" in result

    def test_missing_batch_key(self, profile):
        # no batch AND no healed_df → KeyError on state["batch"]
        state = PipelineState(
            profile=profile,
            batch_id="err",
            diagnosis_report=_make_impute_diagnosis_report(),
        )
        result = fixer_node(state)
        assert "error" in result

    def test_error_is_string(self, clean_df, profile):
        state = make_initial_state(clean_df, profile)
        # diagnosis_report=None → error
        result = fixer_node(state)
        assert isinstance(result.get("error"), str)

    def test_error_contains_fixer_node(self, clean_df, profile):
        state = make_initial_state(clean_df, profile)
        result = fixer_node(state)
        assert result.get("error", "").startswith("fixer_node failed:")

    def test_prior_error_returns_empty_dict(self, clean_df, profile):
        state = make_initial_state(clean_df, profile)
        state["error"] = "upstream failure"
        result = fixer_node(state)
        assert result == {}

    def test_prior_error_no_fixer_report(self, clean_df, profile):
        state = make_initial_state(clean_df, profile)
        state["error"] = "upstream failure"
        result = fixer_node(state)
        assert "fixer_report" not in result

    def test_error_does_not_raise(self, clean_df, profile):
        """fixer_node must never propagate an exception."""
        state = make_initial_state(clean_df, profile)
        # diagnosis_report=None — should set error, not raise
        try:
            fixer_node(state)
        except Exception as exc:
            pytest.fail(f"fixer_node raised an exception: {exc}")


# ═════════════════════════════════════════════════════════════
# 6. Via 3-node graph
# ═════════════════════════════════════════════════════════════

class TestFixerNodeViaGraph:
    """3-node graph: monitor → diagnoser → fixer."""

    def test_graph_compiles(self):
        graph = make_fixer_graph()
        assert graph is not None

    def test_graph_returns_dict(self, clean_df, profile):
        graph  = make_fixer_graph()
        result = graph.invoke(make_initial_state(clean_df, profile, batch_id="gc"))
        assert isinstance(result, dict)

    def test_fixer_report_in_final_state(self, clean_df, profile):
        graph  = make_fixer_graph()
        result = graph.invoke(make_initial_state(clean_df, profile))
        assert "fixer_report" in result

    def test_healed_df_in_final_state(self, clean_df, profile):
        graph  = make_fixer_graph()
        result = graph.invoke(make_initial_state(clean_df, profile))
        assert "healed_df" in result

    def test_monitor_report_preserved(self, clean_df, profile):
        graph  = make_fixer_graph()
        result = graph.invoke(make_initial_state(clean_df, profile))
        assert "monitor_report" in result

    def test_diagnosis_report_preserved(self, clean_df, profile):
        graph  = make_fixer_graph()
        result = graph.invoke(make_initial_state(clean_df, profile))
        assert "diagnosis_report" in result

    def test_batch_preserved(self, clean_df, profile):
        graph  = make_fixer_graph()
        result = graph.invoke(make_initial_state(clean_df, profile))
        assert "batch" in result

    def test_pass_number_preserved(self, clean_df, profile):
        graph  = make_fixer_graph()
        result = graph.invoke(make_initial_state(clean_df, profile))
        assert result.get("pass_number") == 1

    def test_clean_zero_applied(self, clean_df, profile):
        graph  = make_fixer_graph()
        result = graph.invoke(
            make_initial_state(clean_df, profile, batch_id="graph_clean")
        )
        assert result["fixer_report"]["summary"]["applied"] == 0

    def test_broken_batch_heals_data(self, broken_df, profile):
        graph  = make_fixer_graph()
        result = graph.invoke(
            make_initial_state(
                broken_df, profile,
                batch_id="graph_broken",
                allow_approval_override=True,
            )
        )
        assert result["fixer_report"]["summary"]["applied"] > 0
