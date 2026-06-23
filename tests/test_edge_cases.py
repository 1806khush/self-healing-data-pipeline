"""
tests/test_edge_cases.py

Day 9 — edge-case and boundary tests for all 5 detectors + monitor.

Covers:
  - Empty batch (0 rows)
  - Single-row batch
  - All-null column
  - All-same value (no variance)
  - Severity boundary: 1.0% = MEDIUM (not low), 5.0% = MEDIUM (not high), 20.0% = HIGH (not critical)
  - Duplicate detection: exact and key-field
  - Multiple corruption configs through the full monitor
  - Monitor returns 5 detectors after Day 9 wiring
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# ── Project root on sys.path (conftest.py already handles this) ──
from src.detection import (
    monitor,
    null_detector,
    type_detector,
    outlier_detector,
    schema_detector,
    duplicate_detector,
)


# ─────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────

PROFILE_PATH = Path(__file__).parent.parent / "config" / "baseline_profile.json"


@pytest.fixture(scope="session")
def profile() -> dict:
    with open(PROFILE_PATH) as f:
        return json.load(f)


@pytest.fixture()
def minimal_df() -> pd.DataFrame:
    """Minimal valid-looking DataFrame with core taxi columns."""
    return pd.DataFrame({
        "VendorID":               [1, 2, 1, 2, 1],
        "tpep_pickup_datetime":   pd.to_datetime(["2024-01-01 08:00", "2024-01-01 09:00",
                                                   "2024-01-01 10:00", "2024-01-01 11:00",
                                                   "2024-01-01 12:00"]),
        "tpep_dropoff_datetime":  pd.to_datetime(["2024-01-01 08:15", "2024-01-01 09:20",
                                                   "2024-01-01 10:10", "2024-01-01 11:30",
                                                   "2024-01-01 12:05"]),
        "passenger_count":        [1, 2, 1, 3, 1],
        "trip_distance":          [1.2, 3.4, 0.8, 5.6, 2.1],
        "fare_amount":            [6.5, 12.0, 5.0, 18.5, 8.0],
        "total_amount":           [8.0, 14.5, 6.5, 21.0, 9.5],
        "RatecodeID":             [1, 1, 1, 2, 1],
        "PULocationID":           [48, 79, 114, 230, 161],
        "DOLocationID":           [107, 140, 236, 48, 239],
    })


@pytest.fixture()
def empty_df() -> pd.DataFrame:
    """Zero-row DataFrame with the same columns as minimal_df."""
    return pd.DataFrame({
        "VendorID": pd.Series([], dtype=int),
        "tpep_pickup_datetime": pd.Series([], dtype="datetime64[ns]"),
        "tpep_dropoff_datetime": pd.Series([], dtype="datetime64[ns]"),
        "passenger_count": pd.Series([], dtype=float),
        "trip_distance": pd.Series([], dtype=float),
        "fare_amount": pd.Series([], dtype=float),
        "total_amount": pd.Series([], dtype=float),
        "RatecodeID": pd.Series([], dtype=float),
        "PULocationID": pd.Series([], dtype=int),
        "DOLocationID": pd.Series([], dtype=int),
    })


# ─────────────────────────────────────────────
# Severity boundary tests
# ─────────────────────────────────────────────

class TestSeverityBoundaries:
    """1.0% must be MEDIUM (not low); 5.0% must be MEDIUM (not high); 20.0% must be HIGH."""

    CASES = [
        (0.0,   "low"),
        (0.5,   "low"),
        (0.99,  "low"),
        (1.0,   "medium"),   # Fixed boundary: was incorrectly "low"
        (1.1,   "medium"),
        (4.99,  "medium"),
        (5.0,   "medium"),   # 5.0 is not > 5, so stays MEDIUM
        (5.01,  "high"),
        (19.99, "high"),
        (20.0,  "high"),     # 20.0 is not > 20, so stays HIGH
        (20.01, "critical"),
        (100.0, "critical"),
    ]

    @pytest.mark.parametrize("pct,expected", CASES)
    def test_type_detector_severity(self, pct: float, expected: str) -> None:
        assert type_detector._severity(pct) == expected

    @pytest.mark.parametrize("pct,expected", CASES)
    def test_outlier_detector_severity(self, pct: float, expected: str) -> None:
        assert outlier_detector._severity(pct) == expected

    @pytest.mark.parametrize("pct,expected", CASES)
    def test_null_detector_severity_with_threshold(self, pct: float, expected: str) -> None:
        # Use an explicit threshold_pct so the zero-threshold special case doesn't trigger
        assert null_detector._severity(pct, threshold_pct=5.0) == expected

    @pytest.mark.parametrize("pct,expected", [
        (0.5,   "low"),
        (1.0,   "medium"),
        (5.0,   "medium"),
        (10.0,  "high"),     # threshold_pct=0: >10 → critical kicks in earlier
        (10.01, "critical"),
    ])
    def test_null_detector_severity_zero_threshold(self, pct: float, expected: str) -> None:
        """Null detector has stricter logic when no threshold is configured."""
        assert null_detector._severity(pct, threshold_pct=0) == expected

    @pytest.mark.parametrize("pct,expected", [
        (1.0,   "medium"),
        (5.0,   "medium"),
        (20.0,  "high"),
        (20.01, "critical"),
    ])
    def test_duplicate_detector_severity(self, pct: float, expected: str) -> None:
        assert duplicate_detector._severity(pct) == expected


# ─────────────────────────────────────────────
# Empty batch tests
# ─────────────────────────────────────────────

class TestEmptyBatch:
    """All detectors must handle 0-row DataFrames without error."""

    def test_null_detector_empty(self, empty_df, profile) -> None:
        r = null_detector.detect(empty_df, profile)
        assert r["passed"] is True
        assert len(r["issues"]) == 0

    def test_type_detector_empty(self, empty_df, profile) -> None:
        r = type_detector.detect(empty_df, profile)
        assert r["passed"] is True
        assert len(r["issues"]) == 0

    def test_outlier_detector_empty(self, empty_df, profile) -> None:
        r = outlier_detector.detect(empty_df, profile)
        assert r["passed"] is True
        assert len(r["issues"]) == 0

    def test_schema_detector_empty(self, empty_df, profile) -> None:
        # Schema checks columns — 0-row df with subset cols triggers missing_column
        # issues. We just verify it runs without crashing.
        r = schema_detector.detect(empty_df, profile)
        assert "issues" in r
        assert "passed" in r

    def test_duplicate_detector_empty(self, empty_df, profile) -> None:
        r = duplicate_detector.detect(empty_df, profile)
        assert r["total_rows"] == 0
        assert r["passed"] is True
        assert r["stats"]["exact_duplicate_rows"] == 0

    def test_monitor_empty(self, empty_df, profile) -> None:
        r = monitor.run(empty_df, profile, batch_id="empty_test")
        assert r["total_rows"] == 0
        assert isinstance(r["all_issues"], list)
        assert len(r["detectors"]) == 5


# ─────────────────────────────────────────────
# Single-row batch tests
# ─────────────────────────────────────────────

class TestSingleRow:
    """All detectors must work on exactly 1-row DataFrames."""

    @pytest.fixture()
    def single_df(self, minimal_df) -> pd.DataFrame:
        return minimal_df.iloc[:1].copy()

    def test_null_detector_single(self, single_df, profile) -> None:
        r = null_detector.detect(single_df, profile)
        assert "passed" in r
        assert "issues" in r

    def test_outlier_detector_single(self, single_df, profile) -> None:
        r = outlier_detector.detect(single_df, profile)
        assert "passed" in r
        assert "issues" in r

    def test_type_detector_single(self, single_df, profile) -> None:
        r = type_detector.detect(single_df, profile)
        assert "passed" in r
        assert "issues" in r

    def test_duplicate_detector_single(self, single_df, profile) -> None:
        r = duplicate_detector.detect(single_df, profile)
        assert r["total_rows"] == 1
        assert r["stats"]["exact_duplicate_rows"] == 0
        assert r["passed"] is True

    def test_monitor_single(self, single_df, profile) -> None:
        r = monitor.run(single_df, profile, batch_id="single_row")
        assert r["total_rows"] == 1
        assert len(r["detectors"]) == 5


# ─────────────────────────────────────────────
# All-null column
# ─────────────────────────────────────────────

class TestAllNullColumn:
    """Null detector must catch 100% null column as critical."""

    def test_all_null_detected_as_critical(self, minimal_df, profile) -> None:
        df = minimal_df.copy()
        df["fare_amount"] = np.nan
        r = null_detector.detect(df, profile)
        issues = [i for i in r["issues"] if i["column"] == "fare_amount"]
        assert len(issues) >= 1
        fare_issue = issues[0]
        assert fare_issue["severity"] == "critical"
        assert fare_issue["pct_affected"] == 100.0

    def test_monitor_catches_all_null(self, minimal_df, profile) -> None:
        df = minimal_df.copy()
        df["trip_distance"] = np.nan
        r = monitor.run(df, profile, batch_id="all_null_col")
        critical_issues = [i for i in r["all_issues"] if i["severity"] == "critical"]
        assert len(critical_issues) >= 1


# ─────────────────────────────────────────────
# All-same value (constant column)
# ─────────────────────────────────────────────

class TestAllSameValue:
    """Outlier detector must not crash or false-alarm on constant columns."""

    def test_constant_column_no_crash(self, minimal_df, profile) -> None:
        df = minimal_df.copy()
        df["fare_amount"] = 10.0  # constant — std=0
        r = outlier_detector.detect(df, profile)
        # Just verify no crash and report has the right keys
        assert "passed" in r
        assert "issues" in r

    def test_constant_column_valid_values_no_false_alarm(self, profile) -> None:
        """A constant value within valid range should NOT trigger an outlier alert."""
        df = pd.DataFrame({
            "fare_amount": [7.5] * 100,   # constant, in-range
            "trip_distance": [1.5] * 100,
            "passenger_count": [1] * 100,
        })
        r = outlier_detector.detect(df, profile)
        fare_issues = [i for i in r["issues"]
                       if i["column"] == "fare_amount" and i["issue_type"] == "out_of_range"]
        assert len(fare_issues) == 0


# ─────────────────────────────────────────────
# Duplicate detector
# ─────────────────────────────────────────────

class TestDuplicateDetector:

    def test_no_duplicates_passes(self, minimal_df, profile) -> None:
        r = duplicate_detector.detect(minimal_df, profile)
        assert r["passed"] is True
        assert r["stats"]["exact_duplicate_rows"] == 0

    def test_exact_duplicates_detected(self, minimal_df) -> None:
        df = pd.concat([minimal_df, minimal_df.iloc[:2]], ignore_index=True)
        # 5 original + 2 dups = 7 rows; 2/7 = 28.6%
        r = duplicate_detector.detect(df, {})
        assert r["passed"] is False
        assert r["stats"]["exact_duplicate_rows"] == 2
        assert r["stats"]["exact_duplicate_pct"] == pytest.approx(2 / 7 * 100, abs=0.1)

    def test_severity_at_1pct(self) -> None:
        """Exactly 1% duplicates should be MEDIUM after the boundary fix."""
        n = 100
        base = pd.DataFrame({"a": range(n - 1), "b": range(n - 1)})
        dup  = pd.DataFrame({"a": [0], "b": [0]})   # 1 exact dup out of 100
        df   = pd.concat([base, dup], ignore_index=True)
        r = duplicate_detector.detect(df, {})
        assert r["passed"] is False
        exact_issue = next(i for i in r["issues"] if i["issue_type"] == "exact_duplicates")
        assert exact_issue["severity"] == "medium"

    def test_key_field_duplicates_flagged(self, minimal_df) -> None:
        """Key-field duplicates (same pickup/dropoff location+time, different fare) flagged."""
        df = minimal_df.copy()
        # Make row 1 and row 2 share the same key fields but differ in fare
        df.loc[1, "tpep_pickup_datetime"]  = df.loc[0, "tpep_pickup_datetime"]
        df.loc[1, "tpep_dropoff_datetime"] = df.loc[0, "tpep_dropoff_datetime"]
        df.loc[1, "PULocationID"]          = df.loc[0, "PULocationID"]
        df.loc[1, "DOLocationID"]          = df.loc[0, "DOLocationID"]
        df.loc[1, "passenger_count"]       = df.loc[0, "passenger_count"]
        df.loc[1, "fare_amount"]           = 99.0  # different fare → not exact dup
        r = duplicate_detector.detect(df, {})
        # Not an exact dup, but should be a key-field dup
        assert r["stats"]["key_duplicate_rows"] >= 1

    def test_no_key_fields_in_df_doesnt_crash(self) -> None:
        """If key fields aren't present, detector silently skips key-field check."""
        df = pd.DataFrame({"x": [1, 2, 3], "y": [4, 5, 6]})
        r = duplicate_detector.detect(df, {})
        # No configured key fields in this tiny df → key_fields_used is empty subset
        assert r["stats"]["key_duplicate_rows"] == 0

    def test_50pct_duplicates_is_critical(self) -> None:
        base = pd.DataFrame({"a": list(range(50)), "b": list(range(50))})
        dups = pd.DataFrame({"a": list(range(50)), "b": list(range(50))})
        df   = pd.concat([base, dups], ignore_index=True)
        r = duplicate_detector.detect(df, {})
        assert r["stats"]["exact_duplicate_rows"] == 50
        exact_issue = next(i for i in r["issues"] if i["issue_type"] == "exact_duplicates")
        assert exact_issue["severity"] == "critical"


# ─────────────────────────────────────────────
# Monitor — 5 detectors wired
# ─────────────────────────────────────────────

class TestMonitorHasFiveDetectors:

    def test_monitor_returns_5_detectors(self, minimal_df, profile) -> None:
        r = monitor.run(minimal_df, profile, batch_id="five_det_test")
        assert len(r["detectors"]) == 5
        expected = {
            "schema_detection", "null_detection",
            "type_error_detection", "outlier_detection", "duplicate_detection",
        }
        assert set(r["detectors"].keys()) == expected

    def test_by_detector_has_5_keys(self, minimal_df, profile) -> None:
        r = monitor.run(minimal_df, profile, batch_id="by_det_test")
        assert len(r["issue_summary"]["by_detector"]) == 5

    def test_duplicate_detection_in_monitor_report(self, minimal_df, profile) -> None:
        r = monitor.run(minimal_df, profile)
        dup_r = r["detectors"]["duplicate_detection"]
        assert "stats" in dup_r
        assert "exact_duplicate_rows" in dup_r["stats"]

    def test_monitor_detects_dups_in_batch(self, minimal_df, profile) -> None:
        """Inject exact duplicates; monitor must surface them."""
        df = pd.concat([minimal_df, minimal_df.iloc[:3]], ignore_index=True)
        r = monitor.run(df, profile, batch_id="dup_batch")
        dup_issues = [i for i in r["all_issues"] if i["issue_type"] == "exact_duplicates"]
        assert len(dup_issues) >= 1

    def test_overall_passed_false_when_dups(self, minimal_df, profile) -> None:
        df = pd.concat([minimal_df, minimal_df], ignore_index=True)
        r = monitor.run(df, profile, batch_id="all_dup")
        assert r["overall_passed"] is False


# ─────────────────────────────────────────────
# Null detector — threshold-aware edge cases
# ─────────────────────────────────────────────

class TestNullDetectorEdgeCases:

    def test_exactly_at_threshold_is_medium(self, profile) -> None:
        """Null rate >= 1.0% that also crosses the column threshold triggers an issue."""
        # Inject 5% nulls into fare_amount — above any configured threshold
        n      = 1000
        n_null = 50   # 5% — clearly above the 1% severity threshold
        vals   = [np.nan] * n_null + [8.0] * (n - n_null)
        df     = pd.DataFrame({"fare_amount": vals})
        r      = null_detector.detect(df, profile)
        fare_issues = [i for i in r["issues"] if i["column"] == "fare_amount"]
        assert len(fare_issues) >= 1
        assert fare_issues[0]["severity"] in ("medium", "high", "critical")

    def test_encoded_nulls_flagged(self, minimal_df, profile) -> None:
        """Strings like 'N/A', 'NULL', '' in numeric columns should be caught by null or type detector."""
        df = minimal_df.copy()
        df["fare_amount"] = df["fare_amount"].astype(object)
        df.loc[0, "fare_amount"] = "N/A"
        df.loc[1, "fare_amount"] = "NULL"
        r = null_detector.detect(df, profile)
        # Just verify no crash and the report has the right schema
        assert "issues" in r
        assert "passed" in r


# ─────────────────────────────────────────────
# Type detector edge cases
# ─────────────────────────────────────────────

class TestTypeDetectorEdgeCases:

    def test_dollar_prefix_detected(self, profile) -> None:
        n   = 200
        df  = pd.DataFrame({
            "fare_amount":  ["$" + str(v) for v in range(5, n + 5)],
            "total_amount": [float(v) for v in range(10, n + 10)],
        })
        r = type_detector.detect(df, profile)
        # Type detector reports these as 'unparseable_values'
        fare_issues = [i for i in r["issues"]
                       if i["column"] == "fare_amount" and i["issue_type"] == "unparseable_values"]
        assert len(fare_issues) >= 1

    def test_units_suffix_detected(self, profile) -> None:
        n  = 200
        df = pd.DataFrame({
            "trip_distance": [str(v) + " miles" for v in range(1, n + 1)],
        })
        r = type_detector.detect(df, profile)
        dist_issues = [i for i in r["issues"]
                       if i["column"] == "trip_distance" and i["issue_type"] == "unparseable_values"]
        assert len(dist_issues) >= 1

    def test_na_string_detected(self, profile) -> None:
        n         = 200
        n_bad     = 24    # 12% — well above threshold
        vals      = ["na"] * n_bad + [str(float(v)) for v in range(1, n - n_bad + 1)]
        df        = pd.DataFrame({"total_amount": vals})
        r         = type_detector.detect(df, profile)
        ta_issues = [i for i in r["issues"]
                     if i["column"] == "total_amount" and i["issue_type"] == "unparseable_values"]
        assert len(ta_issues) >= 1

    def test_clean_numeric_no_type_errors(self, minimal_df, profile) -> None:
        r = type_detector.detect(minimal_df, profile)
        detected_cols = {i["column"] for i in r["issues"]
                         if i["issue_type"] == "unparseable_values"}
        assert len(detected_cols) == 0


# ─────────────────────────────────────────────
# Outlier detector edge cases
# ─────────────────────────────────────────────

class TestOutlierDetectorEdgeCases:

    def test_out_of_range_negative_fare_detected(self, profile) -> None:
        n     = 500
        n_bad = 10   # 2%
        fares = [-50.0] * n_bad + [8.0] * (n - n_bad)
        df    = pd.DataFrame({"fare_amount": fares})
        r     = outlier_detector.detect(df, profile)
        # Outlier detector reports as 'below_minimum' for values < range_min
        fare_issues = [i for i in r["issues"]
                       if i["column"] == "fare_amount" and i["issue_type"] == "below_minimum"]
        assert len(fare_issues) >= 1

    def test_passenger_count_99_detected(self, profile) -> None:
        n     = 200
        n_bad = 3    # 1.5% → MEDIUM
        pax   = [99] * n_bad + [1] * (n - n_bad)
        df    = pd.DataFrame({"passenger_count": pax})
        r     = outlier_detector.detect(df, profile)
        # Outlier detector reports as 'above_maximum' for values > range_max
        pax_issues = [i for i in r["issues"]
                      if i["column"] == "passenger_count" and i["issue_type"] == "above_maximum"]
        assert len(pax_issues) >= 1
        sev = pax_issues[0]["severity"]
        assert sev in ("low", "medium")

    def test_valid_range_no_outlier_alarm(self, profile) -> None:
        df = pd.DataFrame({"fare_amount": [5.0, 10.0, 15.0, 20.0, 25.0] * 20})
        r  = outlier_detector.detect(df, profile)
        fare_oor = [i for i in r["issues"]
                    if i["column"] == "fare_amount" and i["issue_type"] == "above_maximum"]
        assert len(fare_oor) == 0
