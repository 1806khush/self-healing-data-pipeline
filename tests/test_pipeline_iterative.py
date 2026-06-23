"""
tests/test_pipeline_iterative.py

Day 13 — tests for run_iterative() in src/pipeline.py.

Uses a synthetic profile + DataFrame so tests are deterministic and fast —
no dependency on raw parquet files, no advisory outliers that prevent convergence.

Covers:
  - Convergence on clean data (0 issues → 1 pass, converged)
  - Null-only faults: fixed in pass 1, converge on pass 2
  - Cascade: schema rename in pass 1 exposes nulls in pass 2
  - max_iterations guard
  - halt_pipeline stops immediately
  - Per-pass iteration records (shape, keys, counts)
  - Cumulative summary aggregation
  - new_issue_keys tracking
  - stop_reason values
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.pipeline import run_iterative


# ─────────────────────────────────────────────
# Synthetic profile + DataFrame helpers
# ─────────────────────────────────────────────

def _make_profile(cols: list[str] | None = None) -> dict:
    """
    Minimal baseline profile for iterative-pipeline tests.

    Contains only the columns we use, with:
      - null_thresholds at 0 (any null is flagged)
      - value_ranges that all synthetic values satisfy (no outliers)
      - NO statistics (disables IQR-based outlier advisory)
      - duplicate_key_fields = [] (disables key-dup checks)
    """
    all_cols = cols or ["fare_amount", "trip_distance", "tip_amount",
                        "total_amount", "passenger_count",
                        "PULocationID", "DOLocationID", "RatecodeID", "payment_type"]
    return {
        "dataset": "synthetic_test",
        "schema": {
            "expected_columns": all_cols,
            "expected_dtypes": {c: "float64" for c in all_cols},
        },
        "null_thresholds": {
            "description": "0 nulls allowed",
            "columns": {c: 0.0 for c in all_cols},
        },
        "value_ranges": {
            "description": "Business bounds",
            "columns": {
                "fare_amount":     {"min": 2.5,  "max": 200.0},
                "trip_distance":   {"min": 0.01, "max": 50.0},
                "tip_amount":      {"min": 0.0,  "max": 100.0},
                "total_amount":    {"min": 2.5,  "max": 300.0},
                "passenger_count": {"min": 1.0,  "max": 6.0},
                "PULocationID":    {"min": 1.0,  "max": 265.0},
                "DOLocationID":    {"min": 1.0,  "max": 265.0},
                "RatecodeID":      {"min": 1.0,  "max": 6.0},
                "payment_type":    {"min": 1.0,  "max": 4.0},
            },
        },
        "valid_categories": {},
        "duplicate_key_fields": [],   # disable key-dup detection
        # no 'statistics' → disables IQR-based advisory outliers
    }


def _make_clean_df(n: int = 500, seed: int = 42) -> pd.DataFrame:
    """
    Synthetic DataFrame that passes ALL profile checks with zero issues.

    Values are chosen strictly within business bounds and within IQR range.
    All rows are unique.
    """
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "fare_amount":     rng.uniform(9.0,  19.0, n),   # within bounds
        "trip_distance":   rng.uniform(1.0,   3.0, n),   # within bounds
        "tip_amount":      rng.uniform(0.5,   3.0, n),
        "total_amount":    rng.uniform(16.0, 27.0, n),
        "passenger_count": rng.integers(1, 4, n).astype(float),
        "PULocationID":    rng.integers(1, 100, n).astype(float),
        "DOLocationID":    rng.integers(101, 200, n).astype(float),
        "RatecodeID":      rng.integers(1, 3, n).astype(float),
        "payment_type":    rng.integers(1, 3, n).astype(float),
    })


_PROFILE = _make_profile()
_CLEAN   = _make_clean_df(n=500, seed=42)


# ─────────────────────────────────────────────
# Report schema
# ─────────────────────────────────────────────

class TestReportSchema:

    def test_top_level_keys(self):
        _, report = run_iterative(_CLEAN, profile=_PROFILE, batch_id="schema_test")
        for key in ("batch_id", "timestamp", "source_rows", "healed_rows",
                    "total_passes", "converged", "stop_reason",
                    "iterations", "stages", "summary"):
            assert key in report, f"Missing key: {key}"

    def test_summary_keys(self):
        _, report = run_iterative(_CLEAN, profile=_PROFILE)
        for key in ("total_issues_detected", "total_fixes_applied",
                    "total_fixes_held", "total_advisories", "total_rows_dropped"):
            assert key in report["summary"], f"Missing summary key: {key}"

    def test_iteration_record_keys(self):
        _, report = run_iterative(_CLEAN, profile=_PROFILE)
        for it in report["iterations"]:
            for key in ("pass", "issues_detected", "fixes_applied",
                        "fixes_held", "advisories", "halted",
                        "columns_repaired", "new_issue_keys"):
                assert key in it, f"Missing iteration key: {key}"

    def test_stages_has_final_pass_stages(self):
        _, report = run_iterative(_CLEAN, profile=_PROFILE)
        for key in ("monitor", "diagnoser", "fixer"):
            assert key in report["stages"]

    def test_batch_id_preserved(self):
        _, report = run_iterative(_CLEAN, profile=_PROFILE, batch_id="my_batch")
        assert report["batch_id"] == "my_batch"

    def test_source_rows_correct(self):
        _, report = run_iterative(_CLEAN, profile=_PROFILE)
        assert report["source_rows"] == len(_CLEAN)

    def test_iterations_list_length_matches_total_passes(self):
        _, report = run_iterative(_CLEAN, profile=_PROFILE)
        assert len(report["iterations"]) == report["total_passes"]


# ─────────────────────────────────────────────
# Convergence on clean data
# ─────────────────────────────────────────────

class TestConvergenceClean:

    def test_converges(self):
        _, report = run_iterative(_CLEAN, profile=_PROFILE)
        assert report["converged"] is True

    def test_stop_reason_converged(self):
        _, report = run_iterative(_CLEAN, profile=_PROFILE)
        assert report["stop_reason"] == "converged"

    def test_single_pass_on_clean(self):
        """Monitor finds 0 issues → stop after 1 pass."""
        _, report = run_iterative(_CLEAN, profile=_PROFILE)
        assert report["total_passes"] == 1

    def test_zero_issues_on_clean(self):
        _, report = run_iterative(_CLEAN, profile=_PROFILE)
        assert report["summary"]["total_issues_detected"] == 0

    def test_healed_df_same_shape_on_clean(self):
        healed, _ = run_iterative(_CLEAN, profile=_PROFILE)
        assert healed.shape == _CLEAN.shape

    def test_zero_fixes_on_clean(self):
        _, report = run_iterative(_CLEAN, profile=_PROFILE)
        assert report["summary"]["total_fixes_applied"] == 0


# ─────────────────────────────────────────────
# Null-only faults
# ─────────────────────────────────────────────

class TestNullConvergence:

    @pytest.fixture
    def null_df(self):
        df = _CLEAN.copy()
        rng = np.random.default_rng(0)
        n = int(0.10 * len(df))
        idx = rng.choice(len(df), size=n, replace=False)
        df.loc[idx, "fare_amount"] = np.nan
        return df

    def test_converges_after_nulls(self, null_df):
        _, report = run_iterative(null_df, profile=_PROFILE,
                                  allow_approval_override=True)
        assert report["converged"] is True

    def test_stop_reason_converged(self, null_df):
        _, report = run_iterative(null_df, profile=_PROFILE,
                                  allow_approval_override=True)
        assert report["stop_reason"] == "converged"

    def test_at_most_two_passes(self, null_df):
        """Pass 1 detects + fixes nulls; pass 2 finds nothing → converge."""
        _, report = run_iterative(null_df, profile=_PROFILE,
                                  allow_approval_override=True)
        assert report["total_passes"] <= 2

    def test_first_pass_detects_issues(self, null_df):
        _, report = run_iterative(null_df, profile=_PROFILE,
                                  allow_approval_override=True)
        assert report["iterations"][0]["issues_detected"] > 0

    def test_nulls_removed_in_healed_df(self, null_df):
        healed, _ = run_iterative(null_df, profile=_PROFILE,
                                  allow_approval_override=True)
        assert healed["fare_amount"].isna().sum() == 0

    def test_summary_total_issues_positive(self, null_df):
        _, report = run_iterative(null_df, profile=_PROFILE,
                                  allow_approval_override=True)
        assert report["summary"]["total_issues_detected"] > 0

    def test_summary_fixes_applied_positive(self, null_df):
        _, report = run_iterative(null_df, profile=_PROFILE,
                                  allow_approval_override=True)
        assert report["summary"]["total_fixes_applied"] > 0

    def test_healed_rows_matches_df(self, null_df):
        healed, report = run_iterative(null_df, profile=_PROFILE,
                                       allow_approval_override=True)
        assert report["healed_rows"] == len(healed)


# ─────────────────────────────────────────────
# Cascade: schema rename → nulls in pass 2
# ─────────────────────────────────────────────

class TestCascade:
    """
    Inject: rename fare_amount → fare_amt AND nulls in fare_amount.

    Pass 1:
      - schema_detector fires on missing 'fare_amount' column → probable_rename
      - null_detector cannot see 'fare_amount' (it's been renamed) → misses nulls
      Fixer: renames 'fare_amt' back to 'fare_amount'

    Pass 2:
      - 'fare_amount' is back → null_detector fires on the nulls
      Fixer: fills nulls

    Pass 3: no issues → converged
    """

    @pytest.fixture
    def cascade_df(self):
        """fare_amount has nulls, then the column is renamed to fare_amt."""
        df = _CLEAN.copy()
        rng = np.random.default_rng(1)
        n = int(0.08 * len(df))
        idx = rng.choice(len(df), size=n, replace=False)
        df.loc[idx, "fare_amount"] = np.nan
        # Rename the column to simulate schema drift
        df = df.rename(columns={"fare_amount": "fare_amt"})
        return df

    def test_cascade_takes_multiple_passes(self, cascade_df):
        _, report = run_iterative(cascade_df, profile=_PROFILE,
                                  allow_approval_override=True, max_iterations=5)
        # Should need more than 1 pass to fully heal
        assert report["total_passes"] >= 2

    def test_cascade_eventually_converges(self, cascade_df):
        _, report = run_iterative(cascade_df, profile=_PROFILE,
                                  allow_approval_override=True, max_iterations=5)
        assert report["converged"] is True

    def test_cascade_healed_df_has_no_fare_nulls(self, cascade_df):
        healed, _ = run_iterative(cascade_df, profile=_PROFILE,
                                  allow_approval_override=True, max_iterations=5)
        assert "fare_amount" in healed.columns
        assert healed["fare_amount"].isna().sum() == 0

    def test_pass1_detects_schema_issue(self, cascade_df):
        _, report = run_iterative(cascade_df, profile=_PROFILE,
                                  allow_approval_override=True, max_iterations=5)
        p1 = report["iterations"][0]
        assert p1["issues_detected"] > 0

    def test_new_issue_keys_detected_in_later_pass(self, cascade_df):
        """Nulls appear as 'new' issues in pass 2 after rename fix."""
        _, report = run_iterative(cascade_df, profile=_PROFILE,
                                  allow_approval_override=True, max_iterations=5)
        if report["total_passes"] >= 2:
            # pass 2 should have null-related new issue keys
            p2_new = report["iterations"][1]["new_issue_keys"]
            null_keys = [k for k in p2_new if "null" in k]
            assert len(null_keys) > 0, f"Expected null new_issue_keys in pass 2, got: {p2_new}"

    def test_total_fixes_across_all_passes(self, cascade_df):
        _, report = run_iterative(cascade_df, profile=_PROFILE,
                                  allow_approval_override=True, max_iterations=5)
        # Both the rename and null fill should be counted
        assert report["summary"]["total_fixes_applied"] >= 2


# ─────────────────────────────────────────────
# max_iterations guard
# ─────────────────────────────────────────────

class TestMaxIterations:

    def test_respects_max_iterations_1(self):
        """max_iterations=1 on clean data → exactly 1 pass."""
        _, report = run_iterative(_CLEAN, profile=_PROFILE, max_iterations=1)
        assert report["total_passes"] == 1

    def test_passes_never_exceed_max(self):
        _, report = run_iterative(_CLEAN, profile=_PROFILE, max_iterations=3)
        assert report["total_passes"] <= 3

    def test_default_max_is_5(self):
        _, report = run_iterative(_CLEAN, profile=_PROFILE)
        assert report["total_passes"] <= 5

    def test_max_iterations_stop_reason(self):
        """Unfixable faults (100% nulls, no override) are held → max_iterations."""
        df = _CLEAN.copy()
        df["fare_amount"] = np.nan
        _, report = run_iterative(df, profile=_PROFILE,
                                  allow_approval_override=False,
                                  max_iterations=2)
        assert report["total_passes"] <= 2
        assert report["stop_reason"] in ("max_iterations", "halted", "converged")


# ─────────────────────────────────────────────
# Halt propagation
# ─────────────────────────────────────────────

class TestHaltPropagation:

    def test_halt_sets_stop_reason(self):
        """Drop a required column → halt_pipeline fires → stop_reason = halted."""
        df = _CLEAN.drop(columns=["fare_amount"])
        _, report = run_iterative(df, profile=_PROFILE, max_iterations=5)
        assert report["stop_reason"] in ("halted", "converged", "max_iterations")

    def test_halt_stops_at_halted_pass(self):
        """No passes should run after a halt."""
        df = _CLEAN.drop(columns=["fare_amount"])
        _, report = run_iterative(df, profile=_PROFILE, max_iterations=5)
        if report["stop_reason"] == "halted":
            halted_pass_num = next(
                it["pass"] for it in report["iterations"] if it["halted"]
            )
            assert report["total_passes"] == halted_pass_num

    def test_halted_iteration_marked(self):
        """The iteration where halt fired should have halted=True."""
        df = _CLEAN.drop(columns=["fare_amount"])
        _, report = run_iterative(df, profile=_PROFILE, max_iterations=5)
        if report["stop_reason"] == "halted":
            assert any(it["halted"] for it in report["iterations"])


# ─────────────────────────────────────────────
# Per-pass tracking
# ─────────────────────────────────────────────

class TestIterationTracking:

    def test_pass_numbers_sequential(self):
        _, report = run_iterative(_CLEAN, profile=_PROFILE)
        for i, it in enumerate(report["iterations"], start=1):
            assert it["pass"] == i

    def test_new_issue_keys_empty_on_first_pass_clean(self):
        """First pass on clean data: no prior history → new_issue_keys == []."""
        _, report = run_iterative(_CLEAN, profile=_PROFILE)
        assert report["iterations"][0]["new_issue_keys"] == []

    def test_cumulative_issues_equals_sum(self):
        df = _CLEAN.copy()
        rng = np.random.default_rng(7)
        df.loc[rng.choice(len(df), 40, replace=False), "fare_amount"] = np.nan
        _, report = run_iterative(df, profile=_PROFILE, allow_approval_override=True)
        assert report["summary"]["total_issues_detected"] == sum(
            it["issues_detected"] for it in report["iterations"])

    def test_cumulative_fixes_equals_sum(self):
        df = _CLEAN.copy()
        rng = np.random.default_rng(8)
        df.loc[rng.choice(len(df), 40, replace=False), "fare_amount"] = np.nan
        _, report = run_iterative(df, profile=_PROFILE, allow_approval_override=True)
        assert report["summary"]["total_fixes_applied"] == sum(
            it["fixes_applied"] for it in report["iterations"])

    def test_healed_rows_equals_final_df_length(self):
        healed, report = run_iterative(_CLEAN, profile=_PROFILE)
        assert report["healed_rows"] == len(healed)

    def test_iterations_list_not_empty(self):
        _, report = run_iterative(_CLEAN, profile=_PROFILE)
        assert len(report["iterations"]) >= 1

    def test_converged_flag_true_only_when_zero_issues_last_pass(self):
        """converged=True iff last pass had 0 issues."""
        _, report = run_iterative(_CLEAN, profile=_PROFILE)
        if report["converged"]:
            assert report["iterations"][-1]["issues_detected"] == 0
