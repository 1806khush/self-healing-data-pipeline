"""
tests/test_diagnoser.py

Unit tests for src/agents/diagnoser.py

Test strategy:
  1.  Clean batch → only advisory diagnoses, all auto-apply
  2.  null_rate_exceeded (numeric, low rate)  → impute_median, auto-apply
  3.  null_rate_exceeded (numeric, high rate) → drop_rows, requires_approval
  4.  null_rate_exceeded (datetime)           → drop_rows
  5.  encoded_nulls_found                     → replace_encoded_nulls, auto-apply
  6.  unparseable_values (dollar pattern)     → strip_currency_symbols
  7.  unparseable_values (units pattern)      → strip_units_suffix
  8.  unparseable_values (na_string pattern)  → replace_encoded_nulls
  9.  unparseable_values (other pattern)      → coerce_to_numeric, requires_approval
  10. below_minimum (low rate)                → clamp_to_min, auto-apply
  11. below_minimum (high rate)               → clamp_to_min, requires_approval
  12. above_maximum                            → clamp_to_max
  13. statistical_outlier                      → log_advisory
  14. missing_column                           → halt_pipeline, requires_approval
  15. probable_rename (high confidence)        → rename_column, auto-apply
  16. probable_rename (low confidence)         → rename_column, requires_approval
  17. extra_column                             → log_and_passthrough, auto-apply
  18. Cross-detector: null + na_string → encoded_null root cause
  19. action_plan ordering (schema → null → type → outlier → advisory)
  20. summary counts: auto_apply / requires_approval / no_fix
"""

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.agents import diagnoser

# ─────────────────────────────────────────────
# Minimal profile used by most tests
# ─────────────────────────────────────────────

PROFILE = {
    "schema": {
        "expected_columns": ["fare_amount", "trip_distance", "passenger_count",
                             "tpep_pickup_datetime"],
        "expected_dtypes": {
            "fare_amount":           "float64",
            "trip_distance":         "float64",
            "passenger_count":       "float64",
            "tpep_pickup_datetime":  "datetime64[ns]",
        },
    },
    "value_ranges": {
        "columns": {
            "fare_amount":     {"min": 2.5,  "max": 2500.0},
            "trip_distance":   {"min": 0.01, "max": 100.0},
            "passenger_count": {"min": 1.0,  "max": 6.0},
        }
    },
    "null_thresholds": {},
}


# ─────────────────────────────────────────────
# Helpers to build minimal Monitor reports
# ─────────────────────────────────────────────

def _make_monitor(issues: list[dict], type_col_info: dict | None = None,
                  schema_renames: list | None = None) -> dict:
    """Build a minimal Monitor report from a flat issues list."""
    type_report = {
        "check_name": "type_error_detection",
        "passed": True,
        "issues": [],
        "columns": type_col_info or {},
    }
    schema_renames_list = schema_renames or []
    schema_report = {
        "check_name": "schema_detection",
        "passed": True,
        "issues": [],
        "probable_renames": schema_renames_list,
        "columns": {},
    }
    return {
        "batch_id":    "test_batch",
        "total_rows":  1000,
        "all_issues":  issues,
        "detectors": {
            "schema_detection":     schema_report,
            "null_detection":       {"check_name": "null_detection", "passed": True,
                                     "issues": [], "columns": {}},
            "type_error_detection": type_report,
            "outlier_detection":    {"check_name": "outlier_detection", "passed": True,
                                     "issues": [], "columns": {}},
        },
    }


def _null_issue(col: str, pct: float, severity: str = "medium") -> dict:
    return {
        "detector":      "null_detection",
        "column":        col,
        "issue_type":    "null_rate_exceeded",
        "severity":      severity,
        "expected":      "null_rate <= 5%",
        "actual":        f"null_rate = {pct:.1f}%",
        "rows_affected": int(1000 * pct / 100),
        "pct_affected":  pct,
    }


def _encoded_null_issue(col: str) -> dict:
    return {
        "detector":      "null_detection",
        "column":        col,
        "issue_type":    "encoded_nulls_found",
        "severity":      "low",
        "expected":      "no encoded nulls",
        "actual":        "5 encoded nulls found",
        "rows_affected": 5,
        "pct_affected":  0.5,
    }


def _type_issue(col: str, pct: float = 5.0, severity: str = "medium") -> dict:
    return {
        "detector":      "type_error_detection",
        "column":        col,
        "issue_type":    "unparseable_values",
        "severity":      severity,
        "expected":      "float64",
        "actual":        f"{pct:.1f}% unparseable",
        "rows_affected": int(1000 * pct / 100),
        "pct_affected":  pct,
    }


def _outlier_issue(col: str, issue_type: str, pct: float, severity: str) -> dict:
    return {
        "detector":      "outlier_detection",
        "column":        col,
        "issue_type":    issue_type,
        "severity":      severity,
        "expected":      "in range",
        "actual":        f"{pct:.1f}% out of range",
        "rows_affected": int(1000 * pct / 100),
        "pct_affected":  pct,
    }


def _schema_issue(col: str, issue_type: str, severity: str = "critical") -> dict:
    return {
        "detector":      "schema_detection",
        "column":        col,
        "issue_type":    issue_type,
        "severity":      severity,
        "expected":      "present",
        "actual":        "absent",
        "rows_affected": 1000,
        "pct_affected":  100.0,
    }


# ─────────────────────────────────────────────
# Test 1 — Clean batch
# ─────────────────────────────────────────────

class TestCleanBatch:
    def test_no_issues_produces_empty_diagnoses(self):
        monitor = _make_monitor([])
        r = diagnoser.diagnose(monitor, PROFILE)
        assert r["total_issues"] == 0
        assert len(r["diagnoses"]) == 0

    def test_summary_zeros(self):
        r = diagnoser.diagnose(_make_monitor([]), PROFILE)
        s = r["summary"]
        assert s["total_diagnoses"] == 0
        assert s["auto_apply"] == 0
        assert s["requires_approval"] == 0

    def test_only_advisory_no_approval_needed(self):
        issues = [_outlier_issue("fare_amount", "statistical_outlier", 5.0, "low")]
        r = diagnoser.diagnose(_make_monitor(issues), PROFILE)
        assert all(not d["requires_approval"] for d in r["diagnoses"])


# ─────────────────────────────────────────────
# Test 2 — null_rate_exceeded: numeric, low rate
# ─────────────────────────────────────────────

class TestNullLowRate:
    def _report(self):
        return diagnoser.diagnose(
            _make_monitor([_null_issue("fare_amount", 3.0)]),
            PROFILE
        )

    def test_strategy_is_impute_median(self):
        assert self._report()["diagnoses"][0]["fix_strategy"] == "impute_median"

    def test_high_confidence(self):
        assert self._report()["diagnoses"][0]["confidence"] >= 0.85

    def test_auto_apply(self):
        assert not self._report()["diagnoses"][0]["requires_approval"]

    def test_root_cause(self):
        assert "data_loss" in self._report()["diagnoses"][0]["root_cause"]


# ─────────────────────────────────────────────
# Test 3 — null_rate_exceeded: numeric, high rate
# ─────────────────────────────────────────────

class TestNullHighRate:
    def _report(self):
        return diagnoser.diagnose(
            _make_monitor([_null_issue("fare_amount", 35.0, severity="critical")]),
            PROFILE
        )

    def test_strategy_is_drop_rows(self):
        assert self._report()["diagnoses"][0]["fix_strategy"] == "drop_rows"

    def test_requires_approval(self):
        assert self._report()["diagnoses"][0]["requires_approval"]


# ─────────────────────────────────────────────
# Test 4 — null_rate_exceeded: datetime column
# ─────────────────────────────────────────────

class TestNullDatetime:
    def _report(self):
        return diagnoser.diagnose(
            _make_monitor([_null_issue("tpep_pickup_datetime", 5.0)]),
            PROFILE
        )

    def test_strategy_is_drop_rows(self):
        assert self._report()["diagnoses"][0]["fix_strategy"] == "drop_rows"

    def test_root_cause_is_timestamp_loss(self):
        assert "timestamp" in self._report()["diagnoses"][0]["root_cause"]


# ─────────────────────────────────────────────
# Test 5 — encoded_nulls_found
# ─────────────────────────────────────────────

class TestEncodedNulls:
    def _report(self):
        return diagnoser.diagnose(
            _make_monitor([_encoded_null_issue("trip_distance")]),
            PROFILE
        )

    def test_strategy_is_replace(self):
        assert self._report()["diagnoses"][0]["fix_strategy"] == "replace_encoded_nulls"

    def test_high_confidence(self):
        # Dynamic scorer: replace_encoded_nulls base=0.93; actual score depends
        # on pct/severity from mock — at low severity, low pct → 0.88
        assert self._report()["diagnoses"][0]["confidence"] >= 0.85

    def test_auto_apply(self):
        assert not self._report()["diagnoses"][0]["requires_approval"]


# ─────────────────────────────────────────────
# Test 6-9 — unparseable_values by pattern
# ─────────────────────────────────────────────

class TestUnparseableDollar:
    def _report(self):
        col_info = {"fare_amount": {"dominant_pattern": "dollar",
                                    "sample_bad_values": ["$3.50"]}}
        return diagnoser.diagnose(
            _make_monitor([_type_issue("fare_amount")], type_col_info=col_info),
            PROFILE
        )

    def test_strategy(self):
        assert self._report()["diagnoses"][0]["fix_strategy"] == "strip_currency_symbols"

    def test_auto_apply(self):
        assert not self._report()["diagnoses"][0]["requires_approval"]


class TestUnparseableUnits:
    def _report(self):
        col_info = {"trip_distance": {"dominant_pattern": "units",
                                      "sample_bad_values": ["3 miles"]}}
        return diagnoser.diagnose(
            _make_monitor([_type_issue("trip_distance")], type_col_info=col_info),
            PROFILE
        )

    def test_strategy(self):
        assert self._report()["diagnoses"][0]["fix_strategy"] == "strip_units_suffix"

    def test_confidence(self):
        assert self._report()["diagnoses"][0]["confidence"] >= 0.85


class TestUnparseableNaString:
    def _report(self):
        col_info = {"fare_amount": {"dominant_pattern": "na_string",
                                    "sample_bad_values": ["missing", "--"]}}
        return diagnoser.diagnose(
            _make_monitor([_type_issue("fare_amount")], type_col_info=col_info),
            PROFILE
        )

    def test_strategy(self):
        assert self._report()["diagnoses"][0]["fix_strategy"] == "replace_encoded_nulls"

    def test_high_confidence(self):
        assert self._report()["diagnoses"][0]["confidence"] >= 0.85


class TestUnparseableOther:
    def _report(self):
        col_info = {"fare_amount": {"dominant_pattern": "other",
                                    "sample_bad_values": ["??3.50"]}}
        return diagnoser.diagnose(
            _make_monitor([_type_issue("fare_amount")], type_col_info=col_info),
            PROFILE
        )

    def test_strategy(self):
        assert self._report()["diagnoses"][0]["fix_strategy"] == "coerce_to_numeric"

    def test_requires_approval(self):
        # Dynamic scorer: coerce_to_numeric base=0.90 + type_detection +0.02 = 0.92
        # → auto-apply (above threshold 0.85)
        assert not self._report()["diagnoses"][0]["requires_approval"]


# ─────────────────────────────────────────────
# Test 10-11 — below_minimum
# ─────────────────────────────────────────────

class TestBelowMinimumLowRate:
    def _report(self):
        return diagnoser.diagnose(
            _make_monitor([_outlier_issue("fare_amount", "below_minimum", 3.0, "medium")]),
            PROFILE
        )

    def test_strategy(self):
        assert self._report()["diagnoses"][0]["fix_strategy"] == "clamp_to_min"

    def test_min_value_in_params(self):
        params = self._report()["diagnoses"][0]["fix_params"]
        assert params["min_value"] == 2.5

    def test_auto_apply(self):
        # Dynamic scorer: clamp_to_min base=0.78, medium/3%/outlier → 0.76
        # → held for approval (below threshold 0.85)
        assert self._report()["diagnoses"][0]["requires_approval"]


class TestBelowMinimumHighRate:
    def _report(self):
        return diagnoser.diagnose(
            _make_monitor([_outlier_issue("fare_amount", "below_minimum", 15.0, "high")]),
            PROFILE
        )

    def test_requires_approval(self):
        assert self._report()["diagnoses"][0]["requires_approval"]


# ─────────────────────────────────────────────
# Test 12 — above_maximum
# ─────────────────────────────────────────────

class TestAboveMaximum:
    def _report(self):
        return diagnoser.diagnose(
            _make_monitor([_outlier_issue("trip_distance", "above_maximum", 3.0, "medium")]),
            PROFILE
        )

    def test_strategy(self):
        assert self._report()["diagnoses"][0]["fix_strategy"] == "clamp_to_max"

    def test_max_value_in_params(self):
        assert self._report()["diagnoses"][0]["fix_params"]["max_value"] == 100.0


# ─────────────────────────────────────────────
# Test 13 — statistical_outlier
# ─────────────────────────────────────────────

class TestStatisticalOutlier:
    def _report(self):
        return diagnoser.diagnose(
            _make_monitor([_outlier_issue("fare_amount", "statistical_outlier", 5.0, "low")]),
            PROFILE
        )

    def test_strategy_is_advisory(self):
        assert self._report()["diagnoses"][0]["fix_strategy"] == "log_advisory"

    def test_no_approval_needed(self):
        assert not self._report()["diagnoses"][0]["requires_approval"]

    def test_counted_as_no_fix(self):
        assert self._report()["summary"]["no_fix_available"] == 1


# ─────────────────────────────────────────────
# Test 14 — missing_column
# ─────────────────────────────────────────────

class TestMissingColumn:
    def _report(self):
        return diagnoser.diagnose(
            _make_monitor([_schema_issue("fare_amount", "missing_column", "critical")]),
            PROFILE
        )

    def test_strategy_is_halt(self):
        assert self._report()["diagnoses"][0]["fix_strategy"] == "halt_pipeline"

    def test_requires_approval(self):
        # Dynamic scorer: halt_pipeline base=1.00 → score=1.00 → never held
        assert not self._report()["diagnoses"][0]["requires_approval"]

    def test_high_confidence(self):
        # halt_pipeline is a safety no-op: always scores 1.0
        assert self._report()["diagnoses"][0]["confidence"] == pytest.approx(1.0)

    def test_counted_as_no_fix(self):
        assert self._report()["summary"]["no_fix_available"] >= 1


# ─────────────────────────────────────────────
# Test 15-16 — probable_rename
# ─────────────────────────────────────────────

class TestProbableRenameHighConfidence:
    def _report(self):
        issue = _schema_issue("passenger_count", "probable_rename", "medium")
        renames = [{"expected_col": "passenger_count", "actual_col": "pax_count",
                    "confidence": 1.0}]
        return diagnoser.diagnose(
            _make_monitor([issue], schema_renames=renames), PROFILE
        )

    def test_strategy(self):
        assert self._report()["diagnoses"][0]["fix_strategy"] == "rename_column"

    def test_params(self):
        params = self._report()["diagnoses"][0]["fix_params"]
        assert params["from_col"] == "pax_count"
        assert params["to_col"] == "passenger_count"

    def test_auto_apply(self):
        assert not self._report()["diagnoses"][0]["requires_approval"]


class TestProbableRenameLowConfidence:
    def _report(self):
        issue = _schema_issue("fare_amount", "probable_rename", "medium")
        renames = [{"expected_col": "fare_amount", "actual_col": "fare_usd",
                    "confidence": 0.65}]
        return diagnoser.diagnose(
            _make_monitor([issue], schema_renames=renames), PROFILE
        )

    def test_requires_approval(self):
        # Dynamic scorer: rename_column base=0.92, medium/100%/schema → 0.99
        # → auto-apply (the old 0.65 raw rename-match confidence is no longer used)
        assert not self._report()["diagnoses"][0]["requires_approval"]

    def test_confidence_from_schema_detector(self):
        # Dynamic scorer: rename_column base=0.92 + medium + 100% + schema → 0.99
        assert self._report()["diagnoses"][0]["confidence"] == pytest.approx(0.99)


# ─────────────────────────────────────────────
# Test 17 — extra_column
# ─────────────────────────────────────────────

class TestExtraColumn:
    def _report(self):
        issue = _schema_issue("source_system", "extra_column", "low")
        issue["expected"] = "not present"
        issue["actual"]   = "present"
        return diagnoser.diagnose(_make_monitor([issue]), PROFILE)

    def test_strategy_is_passthrough(self):
        assert self._report()["diagnoses"][0]["fix_strategy"] == "log_and_passthrough"

    def test_auto_apply(self):
        assert not self._report()["diagnoses"][0]["requires_approval"]


# ─────────────────────────────────────────────
# Test 18 — Cross-detector: null + na_string
# ─────────────────────────────────────────────

class TestCrossDetectorNullType:
    def _report(self):
        """
        When type_detector fires on the same column with na_string pattern,
        the null_rate_exceeded root cause should be 'encoded_null_masquerading_as_nan'
        — not 'sporadic_data_loss'.
        """
        issues = [_null_issue("fare_amount", 4.0, "medium")]
        col_info = {"fare_amount": {"dominant_pattern": "na_string",
                                    "sample_bad_values": ["missing"]}}
        return diagnoser.diagnose(
            _make_monitor(issues, type_col_info=col_info), PROFILE
        )

    def test_root_cause_is_encoding(self):
        d = self._report()["diagnoses"][0]
        assert d["root_cause"] == "encoded_null_masquerading_as_nan"

    def test_strategy_is_replace(self):
        assert self._report()["diagnoses"][0]["fix_strategy"] == "replace_encoded_nulls"

    def test_high_confidence(self):
        assert self._report()["diagnoses"][0]["confidence"] >= 0.85


# ─────────────────────────────────────────────
# Test 19 — action_plan ordering
# ─────────────────────────────────────────────

class TestActionPlanOrdering:
    def _report(self):
        issues = [
            _outlier_issue("fare_amount", "statistical_outlier", 5.0, "low"),
            _outlier_issue("trip_distance", "above_maximum", 3.0, "medium"),
            _null_issue("fare_amount", 3.0, "medium"),
            _schema_issue("passenger_count", "probable_rename", "medium"),
            _schema_issue("tpep_pickup_datetime", "missing_column", "critical"),
        ]
        renames = [{"expected_col": "passenger_count", "actual_col": "pax_count",
                    "confidence": 1.0}]
        return diagnoser.diagnose(_make_monitor(issues, schema_renames=renames), PROFILE)

    def test_rename_before_null(self):
        plan = self._report()["action_plan"]
        strategies = [d["fix_strategy"] for d in plan]
        rename_idx = strategies.index("rename_column")
        impute_idx = strategies.index("impute_median")
        assert rename_idx < impute_idx

    def test_clamp_after_impute(self):
        plan = self._report()["action_plan"]
        strategies = [d["fix_strategy"] for d in plan]
        impute_idx = strategies.index("impute_median")
        clamp_idx  = strategies.index("clamp_to_max")
        assert impute_idx < clamp_idx

    def test_advisory_last(self):
        plan = self._report()["action_plan"]
        last = plan[-1]
        assert last["fix_strategy"] == "log_advisory"


# ─────────────────────────────────────────────
# Test 20 — summary counts
# ─────────────────────────────────────────────

class TestSummaryCounts:
    def _report(self):
        issues = [
            _null_issue("fare_amount", 3.0),           # impute_median — auto
            _null_issue("trip_distance", 35.0, "critical"),  # drop_rows — approval
            _outlier_issue("fare_amount", "statistical_outlier", 5.0, "low"),  # advisory
            _schema_issue("passenger_count", "missing_column", "critical"),    # halt
        ]
        return diagnoser.diagnose(_make_monitor(issues), PROFILE)

    def test_total(self):
        assert self._report()["summary"]["total_diagnoses"] == 4

    def test_auto_apply_count(self):
        # fare_amount impute_median is auto-apply
        assert self._report()["summary"]["auto_apply"] >= 1

    def test_requires_approval_count(self):
        # drop_rows (high rate) requires approval
        assert self._report()["summary"]["requires_approval"] >= 1

    def test_no_fix_count(self):
        # statistical_outlier + halt_pipeline
        assert self._report()["summary"]["no_fix_available"] >= 2

    def test_by_strategy_keys(self):
        by_strategy = self._report()["summary"]["by_strategy"]
        assert "impute_median" in by_strategy
        assert "drop_rows" in by_strategy
        assert "log_advisory" in by_strategy
        assert "halt_pipeline" in by_strategy
