"""
tests/test_fixer.py

Unit tests for src/repair/fixer.py

Test strategy:
  1.  Clean batch (no issues)         → all log_advisory, zero applied
  2.  impute_median                   → nulls filled with correct median
  3.  impute_mode                     → categorical nulls filled with mode
  4.  drop_rows                       → null rows removed, count matches
  5.  replace_encoded_nulls           → na-strings become NaN
  6.  strip_currency_symbols          → "$12.50" → 12.50
  7.  strip_units_suffix              → "3 miles" → 3.0
  8.  coerce_to_numeric               → unparseable → NaN
  9.  clamp_to_min                    → values below bound clamped
  10. clamp_to_max                    → values above bound clamped
  11. rename_column                   → column correctly renamed
  12. log_and_passthrough             → status=advisory, df unchanged
  13. approval gate                   → requires_approval=True → skipped_approval
  14. allow_approval_override=True    → low-confidence fix IS applied
  15. halt_pipeline                   → halted=True, loop stops immediately
  16. unknown strategy                → status=failed, df unchanged
  17. summary counts                  → applied + skipped + advisory == total
  18. action_plan ordering respected  → schema fixes run before null fixes
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# ── project root on path ──
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.repair import fixer


# ─────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────

def _make_diag(
    issue_index: int = 0,
    column: str = "fare_amount",
    issue_type: str = "null_rate_exceeded",
    severity: str = "medium",
    fix_strategy: str = "impute_median",
    fix_params: dict | None = None,
    confidence: float = 0.90,
    requires_approval: bool = False,
    notes: str = "test",
) -> dict:
    return {
        "issue_index":       issue_index,
        "detector":          "null_detection",
        "column":            column,
        "issue_type":        issue_type,
        "severity":          severity,
        "root_cause":        "test",
        "fix_strategy":      fix_strategy,
        "fix_params":        fix_params or {"column": column, "strategy": "median"},
        "confidence":        confidence,
        "requires_approval": requires_approval,
        "notes":             notes,
    }


def _make_report(diagnoses: list[dict], batch_id: str = "test_batch") -> dict:
    return {
        "batch_id":  batch_id,
        "timestamp": "2024-01-01T00:00:00+00:00",
        "total_issues": len(diagnoses),
        "diagnoses": diagnoses,
        "action_plan": diagnoses,   # already ordered for simplicity in tests
        "summary": {},
    }


def _simple_df(n: int = 100) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    return pd.DataFrame({
        "fare_amount":    rng.uniform(5, 50, n).astype(float),
        "trip_distance":  rng.uniform(0.5, 20, n).astype(float),
        "passenger_count": rng.integers(1, 7, n).astype(float),
        "store_and_fwd_flag": np.where(rng.random(n) > 0.1, "N", "Y"),
    })


# ─────────────────────────────────────────────
# 1. Clean batch — no issues
# ─────────────────────────────────────────────

def test_no_issues_returns_df_unchanged():
    df = _simple_df()
    report = _make_report([])
    healed, rep = fixer.fix(df, report)
    assert healed.shape == df.shape
    assert rep["summary"]["applied"] == 0
    assert not rep["halted"]


# ─────────────────────────────────────────────
# 2. impute_median
# ─────────────────────────────────────────────

def test_impute_median_fills_nulls():
    df = _simple_df()
    df.loc[:9, "fare_amount"] = np.nan   # 10 nulls

    expected_median = df["fare_amount"].median()
    diag = _make_diag(fix_strategy="impute_median",
                      fix_params={"column": "fare_amount", "strategy": "median"})
    healed, rep = fixer.fix(df, _make_report([diag]))

    assert healed["fare_amount"].isna().sum() == 0
    assert rep["summary"]["applied"] == 1
    assert rep["repairs"][0]["rows_affected"] == 10
    # All previously-null values should now equal the median
    max_diff = float(abs(healed.loc[:9, "fare_amount"].values - expected_median).max())
    assert max_diff < 0.001, f"Expected values near {expected_median}, max diff was {max_diff}"


def test_impute_median_no_nulls_noop():
    df = _simple_df()
    diag = _make_diag(fix_strategy="impute_median",
                      fix_params={"column": "fare_amount", "strategy": "median"})
    healed, rep = fixer.fix(df, _make_report([diag]))
    assert rep["repairs"][0]["rows_affected"] == 0


# ─────────────────────────────────────────────
# 3. impute_mode
# ─────────────────────────────────────────────

def test_impute_mode_fills_categorical_nulls():
    df = _simple_df()
    df.loc[:4, "store_and_fwd_flag"] = np.nan

    diag = _make_diag(
        column="store_and_fwd_flag",
        issue_type="null_rate_exceeded",
        fix_strategy="impute_mode",
        fix_params={"column": "store_and_fwd_flag", "strategy": "mode"},
    )
    healed, rep = fixer.fix(df, _make_report([diag]))
    assert healed["store_and_fwd_flag"].isna().sum() == 0
    assert rep["summary"]["applied"] == 1


# ─────────────────────────────────────────────
# 4. drop_rows
# ─────────────────────────────────────────────

def test_drop_rows_removes_null_rows():
    df = _simple_df(50)
    df.loc[:4, "fare_amount"] = np.nan

    diag = _make_diag(
        fix_strategy="drop_rows",
        fix_params={"column": "fare_amount", "condition": "is_null"},
        confidence=0.76,
        requires_approval=False,
    )
    healed, rep = fixer.fix(df, _make_report([diag]))
    assert len(healed) == 45
    assert healed["fare_amount"].isna().sum() == 0
    assert rep["repairs"][0]["rows_affected"] == 5


# ─────────────────────────────────────────────
# 5. replace_encoded_nulls
# ─────────────────────────────────────────────

def test_replace_encoded_nulls():
    df = _simple_df()
    df["fare_amount"] = df["fare_amount"].astype(object)
    df.loc[:4, "fare_amount"] = "N/A"
    df.loc[5:9, "fare_amount"] = "null"

    diag = _make_diag(
        fix_strategy="replace_encoded_nulls",
        fix_params={"column": "fare_amount", "replace_with": float("nan")},
    )
    healed, rep = fixer.fix(df, _make_report([diag]))
    assert rep["repairs"][0]["rows_affected"] == 10
    # Those positions should now be NaN
    assert healed.loc[:9, "fare_amount"].isna().all()


# ─────────────────────────────────────────────
# 6. strip_currency_symbols
# ─────────────────────────────────────────────

def test_strip_currency_symbols():
    df = pd.DataFrame({"fare_amount": ["$12.50", "$7.00", 15.0, "$3.25"]})
    diag = _make_diag(
        fix_strategy="strip_currency_symbols",
        fix_params={"column": "fare_amount", "symbols": ["$", "£", "€", "¥"]},
    )
    healed, rep = fixer.fix(df, _make_report([diag]))
    numeric_vals = pd.to_numeric(healed["fare_amount"], errors="coerce")
    assert numeric_vals.isna().sum() == 0
    assert numeric_vals.iloc[0] == pytest.approx(12.50)
    assert numeric_vals.iloc[3] == pytest.approx(3.25)
    assert rep["summary"]["applied"] == 1


# ─────────────────────────────────────────────
# 7. strip_units_suffix
# ─────────────────────────────────────────────

def test_strip_units_suffix():
    df = pd.DataFrame({"trip_distance": ["3.5 miles", "1 miles", "10.2 km", 5.0]})
    diag = _make_diag(
        column="trip_distance",
        fix_strategy="strip_units_suffix",
        fix_params={"column": "trip_distance"},
    )
    healed, rep = fixer.fix(df, _make_report([diag]))
    numeric_vals = pd.to_numeric(healed["trip_distance"], errors="coerce")
    assert numeric_vals.iloc[0] == pytest.approx(3.5)
    assert numeric_vals.iloc[1] == pytest.approx(1.0)
    assert rep["summary"]["applied"] == 1


# ─────────────────────────────────────────────
# 8. coerce_to_numeric
# ─────────────────────────────────────────────

def test_coerce_to_numeric():
    df = pd.DataFrame({"fare_amount": ["12.5", "abc", "7.0", "???"]})
    diag = _make_diag(
        fix_strategy="coerce_to_numeric",
        fix_params={"column": "fare_amount", "errors": "coerce"},
    )
    healed, rep = fixer.fix(df, _make_report([diag]))
    assert healed["fare_amount"].iloc[0] == pytest.approx(12.5)
    assert pd.isna(healed["fare_amount"].iloc[1])
    assert rep["summary"]["applied"] == 1


# ─────────────────────────────────────────────
# 9. clamp_to_min
# ─────────────────────────────────────────────

def test_clamp_to_min():
    df = pd.DataFrame({"fare_amount": [-5.0, 0.0, 2.4, 10.0, 50.0]})
    diag = _make_diag(
        fix_strategy="clamp_to_min",
        fix_params={"column": "fare_amount", "min_value": 2.5},
    )
    healed, rep = fixer.fix(df, _make_report([diag]))
    assert (healed["fare_amount"] >= 2.5).all()
    assert rep["repairs"][0]["rows_affected"] == 3   # -5, 0, 2.4


# ─────────────────────────────────────────────
# 10. clamp_to_max
# ─────────────────────────────────────────────

def test_clamp_to_max():
    df = pd.DataFrame({"trip_distance": [1.0, 50.0, 99.9, 200.0, 5000.0]})
    diag = _make_diag(
        column="trip_distance",
        fix_strategy="clamp_to_max",
        fix_params={"column": "trip_distance", "max_value": 100.0},
    )
    healed, rep = fixer.fix(df, _make_report([diag]))
    assert (healed["trip_distance"] <= 100.0).all()
    assert rep["repairs"][0]["rows_affected"] == 2   # 200, 5000


# ─────────────────────────────────────────────
# 11. rename_column
# ─────────────────────────────────────────────

def test_rename_column():
    df = pd.DataFrame({"pax_count": [1, 2, 3], "fare_amount": [10.0, 15.0, 20.0]})
    diag = _make_diag(
        column="passenger_count",
        issue_type="probable_rename",
        fix_strategy="rename_column",
        fix_params={"from_col": "pax_count", "to_col": "passenger_count"},
        confidence=0.90,
    )
    healed, rep = fixer.fix(df, _make_report([diag]))
    assert "passenger_count" in healed.columns
    assert "pax_count" not in healed.columns
    assert rep["summary"]["applied"] == 1


def test_rename_column_missing_source():
    df = _simple_df()
    diag = _make_diag(
        column="passenger_count",
        fix_strategy="rename_column",
        fix_params={"from_col": "does_not_exist", "to_col": "passenger_count"},
    )
    healed, rep = fixer.fix(df, _make_report([diag]))
    # No crash; df unchanged; rows_affected == 0
    assert rep["repairs"][0]["rows_affected"] == 0
    assert list(healed.columns) == list(df.columns)


# ─────────────────────────────────────────────
# 12. log_and_passthrough
# ─────────────────────────────────────────────

def test_log_and_passthrough_noop():
    df = _simple_df()
    diag = _make_diag(
        fix_strategy="log_and_passthrough",
        fix_params={"column": "fare_amount"},
    )
    healed, rep = fixer.fix(df, _make_report([diag]))
    pd.testing.assert_frame_equal(healed, df)
    assert rep["repairs"][0]["status"] == "advisory"


# ─────────────────────────────────────────────
# 13. approval gate — requires_approval=True blocks fix
# ─────────────────────────────────────────────

def test_approval_gate_blocks_low_confidence_fix():
    df = _simple_df()
    df.loc[:19, "fare_amount"] = np.nan   # 20% nulls → low confidence

    diag = _make_diag(
        fix_strategy="impute_median",
        fix_params={"column": "fare_amount", "strategy": "median"},
        confidence=0.72,
        requires_approval=True,
    )
    healed, rep = fixer.fix(df, _make_report([diag]))
    # Fix must NOT have been applied
    assert rep["repairs"][0]["status"] == "skipped_approval"
    assert rep["summary"]["skipped_approval"] == 1
    assert rep["summary"]["applied"] == 0
    assert len(rep["approval_queue"]) == 1
    # DataFrame should be unchanged
    assert healed["fare_amount"].isna().sum() == 20


# ─────────────────────────────────────────────
# 14. allow_approval_override applies low-confidence fix
# ─────────────────────────────────────────────

def test_approval_override_applies_fix():
    df = _simple_df()
    df.loc[:19, "fare_amount"] = np.nan

    diag = _make_diag(
        fix_strategy="impute_median",
        fix_params={"column": "fare_amount", "strategy": "median"},
        confidence=0.72,
        requires_approval=True,
    )
    healed, rep = fixer.fix(df, _make_report([diag]),
                             allow_approval_override=True)
    assert rep["repairs"][0]["status"] == "applied"
    assert healed["fare_amount"].isna().sum() == 0


# ─────────────────────────────────────────────
# 15. halt_pipeline — stops immediately
# ─────────────────────────────────────────────

def test_halt_pipeline_stops_execution():
    df = _simple_df()
    halt_diag = _make_diag(
        column="trip_distance",
        issue_type="missing_column",
        fix_strategy="halt_pipeline",
        fix_params={"column": "trip_distance", "reason": "Column absent — halt."},
        confidence=0.20,
        requires_approval=True,
    )
    # A subsequent fix that should never run
    impute_diag = _make_diag(
        issue_index=1,
        fix_strategy="impute_median",
        fix_params={"column": "fare_amount", "strategy": "median"},
    )
    healed, rep = fixer.fix(df, _make_report([halt_diag, impute_diag]))

    assert rep["halted"] is True
    assert rep["halt_reason"] is not None
    # Only one repair entry — the halt itself; the impute should not appear
    assert len(rep["repairs"]) == 1
    assert rep["repairs"][0]["status"] == "skipped_halt"
    assert len(rep["approval_queue"]) == 1


# ─────────────────────────────────────────────
# 16. unknown strategy → failed
# ─────────────────────────────────────────────

def test_unknown_strategy_logged_as_failed():
    df = _simple_df()
    diag = _make_diag(
        fix_strategy="teleport_column",   # does not exist
        fix_params={"column": "fare_amount"},
    )
    healed, rep = fixer.fix(df, _make_report([diag]))
    assert rep["repairs"][0]["status"] == "failed"
    assert rep["summary"]["failed"] == 1
    pd.testing.assert_frame_equal(healed, df)


# ─────────────────────────────────────────────
# 17. summary counts add up
# ─────────────────────────────────────────────

def test_summary_counts_correct():
    df = _simple_df()
    df.loc[:4, "fare_amount"] = np.nan

    diagnoses = [
        _make_diag(issue_index=0,
                   fix_strategy="impute_median",
                   fix_params={"column": "fare_amount", "strategy": "median"},
                   confidence=0.90),
        _make_diag(issue_index=1,
                   fix_strategy="impute_mode",
                   fix_params={"column": "fare_amount", "strategy": "mode"},
                   confidence=0.65,
                   requires_approval=True),
        _make_diag(issue_index=2,
                   fix_strategy="log_advisory",
                   fix_params={"column": "trip_distance"},
                   confidence=0.99),
    ]
    _, rep = fixer.fix(df, _make_report(diagnoses))
    s = rep["summary"]
    assert s["applied"] == 1
    assert s["skipped_approval"] == 1
    assert s["advisory"] == 1
    assert s["total"] == 3


# ─────────────────────────────────────────────
# 18. action_plan ordering — schema (rename) before null fix
# ─────────────────────────────────────────────

def test_rename_executed_before_impute():
    """
    If the action_plan orders a rename before an impute, the impute must see
    the renamed column name — confirming ordering is respected.
    """
    # DataFrame has 'pax_count', not 'passenger_count'
    df = pd.DataFrame({
        "pax_count":   [1.0, np.nan, 3.0, np.nan, 5.0],
        "fare_amount": [10.0, 20.0, 30.0, 40.0, 50.0],
    })

    rename_diag = _make_diag(
        issue_index=0,
        column="passenger_count",
        issue_type="probable_rename",
        fix_strategy="rename_column",
        fix_params={"from_col": "pax_count", "to_col": "passenger_count"},
        confidence=0.90,
    )
    impute_diag = _make_diag(
        issue_index=1,
        column="passenger_count",
        fix_strategy="impute_median",
        fix_params={"column": "passenger_count", "strategy": "median"},
        confidence=0.88,
    )
    healed, rep = fixer.fix(df, _make_report([rename_diag, impute_diag]))

    assert "passenger_count" in healed.columns
    assert healed["passenger_count"].isna().sum() == 0
    applied = [r for r in rep["repairs"] if r["status"] == "applied"]
    assert len(applied) == 2
0
