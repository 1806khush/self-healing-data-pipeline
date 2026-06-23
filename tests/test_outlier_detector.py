"""
tests/test_outlier_detector.py

Unit tests for src/detection/outlier_detector.py

Test strategy:
  1. Clean data passes
  2. Below-minimum violations detected with correct count + severity
  3. Above-maximum violations detected with correct count + severity
  4. Both below and above in same column
  5. IQR statistical outliers — advisory only (no failure)
  6. Broken batch fixtures — broken_outliers fails, clean/nulls/types pass
  7. Severity scaling
  8. String-type columns handled gracefully (coerced to numeric)
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.detection import outlier_detector

# Minimal profile — subset of real columns for fast unit tests
PROFILE = {
    "value_ranges": {
        "columns": {
            "fare_amount":     {"min": 0.0,  "max": 500.0},
            "trip_distance":   {"min": 0.0,  "max": 100.0},
            "passenger_count": {"min": 1.0,  "max": 6.0},
            "total_amount":    {"min": 0.0,  "max": 600.0},
        }
    }
}

N = 1000

def _base_df() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    return pd.DataFrame({
        "fare_amount":     rng.uniform(3.0, 80.0,  N),
        "trip_distance":   rng.uniform(0.5, 20.0,  N),
        "passenger_count": rng.integers(1, 7,       N).astype(float),
        "total_amount":    rng.uniform(4.0, 100.0, N),
    })


# ─────────────────────────────────────────────
# Test 1 — Clean data passes
# ─────────────────────────────────────────────

class TestCleanData:
    def test_passes(self):
        r = outlier_detector.detect(_base_df(), PROFILE)
        assert r["passed"] is True

    def test_no_violations(self):
        r = outlier_detector.detect(_base_df(), PROFILE)
        violations = [i for i in r["issues"] if i["issue_type"] != "statistical_outlier"]
        assert len(violations) == 0

    def test_zero_range_violations(self):
        r = outlier_detector.detect(_base_df(), PROFILE)
        assert r["summary"]["total_range_violations"] == 0


# ─────────────────────────────────────────────
# Test 2 — Below minimum
# ─────────────────────────────────────────────

class TestBelowMinimum:
    def _df_below(self, col: str, value: float, rate: float) -> pd.DataFrame:
        df = _base_df()
        rng = np.random.default_rng(42)
        idx = rng.choice(N, size=int(N * rate), replace=False)
        df.loc[idx, col] = value
        return df

    def test_below_detected(self):
        df = self._df_below("fare_amount", -500.0, 0.05)
        r = outlier_detector.detect(df, PROFILE)
        assert r["passed"] is False

    def test_below_issue_type(self):
        df = self._df_below("fare_amount", -500.0, 0.05)
        r = outlier_detector.detect(df, PROFILE)
        types = [i["issue_type"] for i in r["issues"]]
        assert "below_minimum" in types

    def test_below_count_accurate(self):
        rate = 0.05
        df = self._df_below("fare_amount", -500.0, rate)
        r = outlier_detector.detect(df, PROFILE)
        cr = r["columns"]["fare_amount"]
        assert cr["below_min_count"] == pytest.approx(int(N * rate), abs=2)

    def test_below_correct_column(self):
        df = self._df_below("trip_distance", -1.0, 0.03)
        r = outlier_detector.detect(df, PROFILE)
        flagged = {i["column"] for i in r["issues"] if i["issue_type"] == "below_minimum"}
        assert "trip_distance" in flagged


# ─────────────────────────────────────────────
# Test 3 — Above maximum
# ─────────────────────────────────────────────

class TestAboveMaximum:
    def _df_above(self, col: str, value: float, rate: float) -> pd.DataFrame:
        df = _base_df()
        rng = np.random.default_rng(42)
        idx = rng.choice(N, size=int(N * rate), replace=False)
        df.loc[idx, col] = value
        return df

    def test_above_detected(self):
        df = self._df_above("trip_distance", 99999.0, 0.03)
        r = outlier_detector.detect(df, PROFILE)
        assert r["passed"] is False

    def test_above_issue_type(self):
        df = self._df_above("trip_distance", 99999.0, 0.03)
        r = outlier_detector.detect(df, PROFILE)
        types = [i["issue_type"] for i in r["issues"]]
        assert "above_maximum" in types

    def test_above_count_accurate(self):
        rate = 0.03
        df = self._df_above("trip_distance", 99999.0, rate)
        r = outlier_detector.detect(df, PROFILE)
        cr = r["columns"]["trip_distance"]
        assert cr["above_max_count"] == pytest.approx(int(N * rate), abs=2)

    def test_actual_max_updated(self):
        df = self._df_above("trip_distance", 99999.0, 0.03)
        r = outlier_detector.detect(df, PROFILE)
        assert r["columns"]["trip_distance"]["actual_max"] == pytest.approx(99999.0)


# ─────────────────────────────────────────────
# Test 4 — Both violations in same column
# ─────────────────────────────────────────────

class TestBothViolations:
    def test_both_detected(self):
        df = _base_df()
        rng = np.random.default_rng(42)
        idx = rng.choice(N, size=60, replace=False)
        df.loc[idx[:30], "fare_amount"] = -500.0   # below min
        df.loc[idx[30:], "fare_amount"] = 9999.0   # above max
        r = outlier_detector.detect(df, PROFILE)
        cr = r["columns"]["fare_amount"]
        assert cr["below_min_count"] > 0
        assert cr["above_max_count"] > 0

    def test_both_in_issues(self):
        df = _base_df()
        rng = np.random.default_rng(42)
        idx = rng.choice(N, size=60, replace=False)
        df.loc[idx[:30], "fare_amount"] = -500.0
        df.loc[idx[30:], "fare_amount"] = 9999.0
        r = outlier_detector.detect(df, PROFILE)
        fare_types = {i["issue_type"] for i in r["issues"] if i["column"] == "fare_amount"}
        assert "below_minimum" in fare_types
        assert "above_maximum" in fare_types


# ─────────────────────────────────────────────
# Test 5 — IQR outliers are advisory only
# ─────────────────────────────────────────────

class TestIQROutliers:
    def test_iqr_does_not_fail_batch(self):
        """Statistical outliers within business bounds should not fail the batch."""
        df = _base_df()
        # Inject a value within bounds but statistically extreme
        df.loc[0, "fare_amount"] = 450.0   # within [0, 500] but far from typical ~3-80
        r = outlier_detector.detect(df, PROFILE)
        # Should still pass (no range violation)
        violations = [i for i in r["issues"] if i["issue_type"] != "statistical_outlier"]
        assert len(violations) == 0

    def test_iqr_outliers_reported_as_low(self):
        """IQR advisory issues must be severity=low."""
        r = outlier_detector.detect(_base_df(), PROFILE)
        iqr_issues = [i for i in r["issues"] if i["issue_type"] == "statistical_outlier"]
        for issue in iqr_issues:
            assert issue["severity"] == "low"

    def test_iqr_disabled(self):
        """include_iqr=False should produce no statistical_outlier issues."""
        r = outlier_detector.detect(_base_df(), PROFILE, include_iqr=False)
        iqr_issues = [i for i in r["issues"] if i["issue_type"] == "statistical_outlier"]
        assert len(iqr_issues) == 0


# ─────────────────────────────────────────────
# Test 6 — Broken batch fixtures
# ─────────────────────────────────────────────

class TestBrokenBatches:
    BROKEN_DIR = PROJECT_ROOT / "data" / "broken"
    FULL_PROFILE = None

    @pytest.fixture(autouse=True)
    def load_profile(self):
        import json
        with open(PROJECT_ROOT / "config" / "baseline_profile.json") as f:
            TestBrokenBatches.FULL_PROFILE = json.load(f)

    def _load(self, fname):
        path = self.BROKEN_DIR / fname
        cols = pd.read_csv(path, nrows=0).columns
        parse = [c for c in ["tpep_pickup_datetime", "tpep_dropoff_datetime"] if c in cols]
        return pd.read_csv(path, parse_dates=parse)

    def test_clean_sample_passes(self):
        df = self._load("clean_sample.csv")
        r = outlier_detector.detect(df, self.FULL_PROFILE, batch_id="clean_sample")
        assert r["passed"] is True

    def test_broken_outliers_fails(self):
        df = self._load("broken_outliers.csv")
        r = outlier_detector.detect(df, self.FULL_PROFILE, batch_id="broken_outliers")
        assert r["passed"] is False

    def test_broken_outliers_catches_correct_columns(self):
        """broken_outliers injects: trip_distance=99999, fare_amount=-500,
           total_amount=-900."""
        df = self._load("broken_outliers.csv")
        r = outlier_detector.detect(df, self.FULL_PROFILE, batch_id="broken_outliers")
        flagged = {i["column"] for i in r["issues"] if i["issue_type"] != "statistical_outlier"}
        assert "trip_distance" in flagged
        assert "fare_amount"   in flagged

    def test_broken_nulls_passes_outlier_check(self):
        """broken_nulls only has NaN — outlier detector should pass."""
        df = self._load("broken_nulls.csv")
        r = outlier_detector.detect(df, self.FULL_PROFILE, batch_id="broken_nulls")
        assert r["passed"] is True

    def test_broken_mixed_heavy_fails(self):
        df = self._load("broken_mixed_heavy.csv")
        r = outlier_detector.detect(df, self.FULL_PROFILE, batch_id="broken_mixed_heavy")
        assert r["passed"] is False


# ─────────────────────────────────────────────
# Test 7 — Severity scaling
# ─────────────────────────────────────────────

class TestSeverityScaling:
    def _report_at_rate(self, rate: float) -> dict:
        df = _base_df()
        rng = np.random.default_rng(42)
        idx = rng.choice(N, size=int(N * rate), replace=False)
        df.loc[idx, "fare_amount"] = -500.0
        return outlier_detector.detect(df, PROFILE)

    def test_low_severity(self):
        r = self._report_at_rate(0.005)
        issues = [i for i in r["issues"] if i["column"] == "fare_amount"
                  and i["issue_type"] == "below_minimum"]
        assert issues[0]["severity"] == "low"

    def test_medium_severity(self):
        r = self._report_at_rate(0.03)
        issues = [i for i in r["issues"] if i["column"] == "fare_amount"
                  and i["issue_type"] == "below_minimum"]
        assert issues[0]["severity"] == "medium"

    def test_high_severity(self):
        r = self._report_at_rate(0.10)
        issues = [i for i in r["issues"] if i["column"] == "fare_amount"
                  and i["issue_type"] == "below_minimum"]
        assert issues[0]["severity"] == "high"

    def test_critical_severity(self):
        r = self._report_at_rate(0.25)
        issues = [i for i in r["issues"] if i["column"] == "fare_amount"
                  and i["issue_type"] == "below_minimum"]
        assert issues[0]["severity"] == "critical"


# ─────────────────────────────────────────────
# Test 8 — Object-dtype column handled gracefully
# ─────────────────────────────────────────────

class TestObjectDtype:
    def test_string_column_coerced(self):
        """Column with mixed float + string values — numeric rows still checked."""
        df = _base_df()
        df["fare_amount"] = df["fare_amount"].astype(object)
        df.loc[0, "fare_amount"] = "N/A"   # one string
        df.loc[1, "fare_amount"] = -500.0  # one violation
        r = outlier_detector.detect(df, PROFILE)
        assert r["passed"] is False
        assert r["columns"]["fare_amount"]["below_min_count"] >= 1
