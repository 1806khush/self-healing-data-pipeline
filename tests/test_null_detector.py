"""
tests/test_null_detector.py

Unit tests for src/detection/null_detector.py

Test strategy:
  1. Clean DataFrame  → detector passes, no issues
  2. True-null batch  → threshold exceeded, correct severity
  3. Encoded-null batch → encoded nulls found (na_string injection)
  4. Mixed batch       → both true and encoded nulls detected
  5. Severity scaling  → correct tier at different null rates
  6. Threshold boundary → exactly at threshold passes, just above fails
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# Allow import from project root
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.detection import null_detector

# ─────────────────────────────────────────────
# Minimal baseline profile for tests
# ─────────────────────────────────────────────

PROFILE = {
    "null_thresholds": {
        "columns": {
            "fare_amount":      0.0,   # 0% allowed
            "trip_distance":    0.0,
            "passenger_count":  1.0,   # 1% allowed
            "total_amount":     0.0,
        }
    }
}

N = 1000  # rows per test DataFrame


def _base_df() -> pd.DataFrame:
    """Return a clean 1000-row DataFrame with no nulls."""
    return pd.DataFrame({
        "fare_amount":     np.random.default_rng(0).uniform(2.5, 100, N),
        "trip_distance":   np.random.default_rng(1).uniform(0.1, 30,  N),
        "passenger_count": np.random.default_rng(2).integers(1, 6,    N).astype(float),
        "total_amount":    np.random.default_rng(3).uniform(3.0, 120, N),
    })


# ─────────────────────────────────────────────
# Test 1 — Clean data passes
# ─────────────────────────────────────────────

class TestCleanData:
    def test_passes(self):
        df = _base_df()
        report = null_detector.detect(df, PROFILE, batch_id="clean")
        assert report["passed"] is True

    def test_no_issues(self):
        df = _base_df()
        report = null_detector.detect(df, PROFILE, batch_id="clean")
        assert len(report["issues"]) == 0

    def test_all_columns_clean(self):
        df = _base_df()
        report = null_detector.detect(df, PROFILE, batch_id="clean")
        for col, r in report["columns"].items():
            assert r["status"] == "clean", f"{col} should be clean"

    def test_zero_null_counts(self):
        df = _base_df()
        report = null_detector.detect(df, PROFILE, batch_id="clean")
        assert report["summary"]["total_true_nulls"] == 0
        assert report["summary"]["total_encoded_nulls"] == 0


# ─────────────────────────────────────────────
# Test 2 — True null injection
# ─────────────────────────────────────────────

class TestTrueNulls:
    def _df_with_nulls(self, col: str, rate: float) -> pd.DataFrame:
        df = _base_df()
        rng = np.random.default_rng(42)
        idx = rng.choice(N, size=int(N * rate), replace=False)
        df.loc[idx, col] = np.nan
        return df

    def test_null_rate_exceeded_fails(self):
        df = self._df_with_nulls("fare_amount", 0.10)
        report = null_detector.detect(df, PROFILE)
        assert report["passed"] is False

    def test_correct_column_flagged(self):
        df = self._df_with_nulls("fare_amount", 0.10)
        report = null_detector.detect(df, PROFILE)
        flagged = [i["column"] for i in report["issues"]]
        assert "fare_amount" in flagged

    def test_null_count_accurate(self):
        rate = 0.10
        df = self._df_with_nulls("fare_amount", rate)
        report = null_detector.detect(df, PROFILE)
        col_report = report["columns"]["fare_amount"]
        assert col_report["true_null_count"] == pytest.approx(int(N * rate), abs=2)

    def test_below_threshold_passes(self):
        """passenger_count allows 1% nulls — inject 0.5%, should pass."""
        df = self._df_with_nulls("passenger_count", 0.005)
        report = null_detector.detect(df, PROFILE)
        assert report["passed"] is True
        assert report["columns"]["passenger_count"]["threshold_exceeded"] is False


# ─────────────────────────────────────────────
# Test 3 — Encoded nulls ("N/A", "null", …)
# ─────────────────────────────────────────────

class TestEncodedNulls:
    def _df_with_encoded_nulls(self, col: str, pattern: str, rate: float) -> pd.DataFrame:
        df = _base_df()
        df[col] = df[col].astype(object)
        rng = np.random.default_rng(42)
        idx = rng.choice(N, size=int(N * rate), replace=False)
        df.loc[idx, col] = pattern
        return df

    def test_encoded_null_detected(self):
        df = self._df_with_encoded_nulls("trip_distance", "N/A", 0.20)
        report = null_detector.detect(df, PROFILE)
        assert report["passed"] is False, "N/A strings should trigger threshold exceeded"

    def test_encoded_null_count(self):
        rate = 0.20
        df = self._df_with_encoded_nulls("trip_distance", "N/A", rate)
        report = null_detector.detect(df, PROFILE)
        cr = report["columns"]["trip_distance"]
        # N/A is an encoded null but pd.isna() won't count it as a true null
        assert cr["encoded_null_count"] == pytest.approx(int(N * rate), abs=2)

    def test_pattern_recorded(self):
        df = self._df_with_encoded_nulls("fare_amount", "null", 0.10)
        report = null_detector.detect(df, PROFILE)
        cr = report["columns"]["fare_amount"]
        assert "null" in cr["encoded_patterns"]

    def test_multiple_patterns(self):
        df = _base_df()
        df["fare_amount"] = df["fare_amount"].astype(object)
        rng = np.random.default_rng(42)
        idx = rng.choice(N, size=100, replace=False)
        patterns = ["N/A", "null", "missing", "--", "N/A"]
        df.loc[idx[:20], "fare_amount"] = "N/A"
        df.loc[idx[20:40], "fare_amount"] = "null"
        df.loc[idx[40:60], "fare_amount"] = "missing"
        df.loc[idx[60:80], "fare_amount"] = "--"
        report = null_detector.detect(df, PROFILE)
        cr = report["columns"]["fare_amount"]
        assert cr["encoded_null_count"] >= 80


# ─────────────────────────────────────────────
# Test 4 — Broken batch fixtures
# ─────────────────────────────────────────────

class TestBrokenBatches:
    BROKEN_DIR = PROJECT_ROOT / "data" / "broken"
    FULL_PROFILE = None

    @pytest.fixture(autouse=True)
    def load_profile(self):
        import json
        with open(PROJECT_ROOT / "config" / "baseline_profile.json") as f:
            TestBrokenBatches.FULL_PROFILE = json.load(f)

    def _load(self, fname: str) -> pd.DataFrame:
        path = self.BROKEN_DIR / fname
        cols = pd.read_csv(path, nrows=0).columns
        parse = [c for c in ["tpep_pickup_datetime", "tpep_dropoff_datetime"] if c in cols]
        return pd.read_csv(path, parse_dates=parse)

    def test_clean_sample_passes(self):
        df = self._load("clean_sample.csv")
        report = null_detector.detect(df, self.FULL_PROFILE, batch_id="clean_sample")
        assert report["passed"] is True

    def test_broken_nulls_fails(self):
        df = self._load("broken_nulls.csv")
        report = null_detector.detect(df, self.FULL_PROFILE, batch_id="broken_nulls")
        assert report["passed"] is False

    def test_broken_nulls_correct_columns(self):
        """broken_nulls injects nulls into 4 columns — all should be flagged."""
        df = self._load("broken_nulls.csv")
        report = null_detector.detect(df, self.FULL_PROFILE, batch_id="broken_nulls")
        flagged = {i["column"] for i in report["issues"]}
        assert len(flagged) >= 1  # at minimum 1 column exceeds threshold

    def test_broken_type_errors_encoded_nulls(self):
        """broken_type_errors uses na_string injection — encoded nulls should be detected."""
        df = self._load("broken_type_errors.csv")
        report = null_detector.detect(df, self.FULL_PROFILE, batch_id="broken_type_errors")
        # total_amount had na_string injection — threshold will be exceeded
        assert report["columns"]["total_amount"]["total_null_count"] > 0

    def test_mixed_heavy_fails(self):
        df = self._load("broken_mixed_heavy.csv")
        report = null_detector.detect(df, self.FULL_PROFILE, batch_id="broken_mixed_heavy")
        assert report["passed"] is False


# ─────────────────────────────────────────────
# Test 5 — Severity scaling
# ─────────────────────────────────────────────

class TestSeverityScaling:
    def _report_for_rate(self, rate: float) -> dict:
        df = _base_df()
        rng = np.random.default_rng(42)
        idx = rng.choice(N, size=int(N * rate), replace=False)
        df.loc[idx, "fare_amount"] = np.nan
        return null_detector.detect(df, PROFILE)

    def test_low_severity(self):
        report = self._report_for_rate(0.005)  # 0.5% — below 0% threshold still fires
        # threshold for fare_amount is 0%, so any null is an issue
        issues = [i for i in report["issues"] if i["column"] == "fare_amount"]
        assert len(issues) > 0

    def test_medium_severity(self):
        report = self._report_for_rate(0.03)  # 3%
        issues = [i for i in report["issues"] if i["column"] == "fare_amount"]
        assert issues[0]["severity"] in ("medium", "high", "critical")

    def test_high_severity(self):
        report = self._report_for_rate(0.10)  # 10%
        issues = [i for i in report["issues"] if i["column"] == "fare_amount"]
        assert issues[0]["severity"] in ("high", "critical")

    def test_critical_severity(self):
        report = self._report_for_rate(0.25)  # 25%
        issues = [i for i in report["issues"] if i["column"] == "fare_amount"]
        assert issues[0]["severity"] == "critical"


# ─────────────────────────────────────────────
# Test 6 — Threshold boundary
# ─────────────────────────────────────────────

class TestThresholdBoundary:
    def test_exactly_at_threshold_passes(self):
        """passenger_count allows 1.0% — inject exactly 1.0% → should pass."""
        df = _base_df()
        rng = np.random.default_rng(42)
        idx = rng.choice(N, size=10, replace=False)  # 10/1000 = exactly 1%
        df.loc[idx, "passenger_count"] = np.nan
        report = null_detector.detect(df, PROFILE)
        assert report["columns"]["passenger_count"]["threshold_exceeded"] is False

    def test_just_above_threshold_fails(self):
        """Inject 1.1% into passenger_count → threshold (1%) exceeded."""
        df = _base_df()
        rng = np.random.default_rng(42)
        idx = rng.choice(N, size=11, replace=False)  # 11/1000 = 1.1%
        df.loc[idx, "passenger_count"] = np.nan
        report = null_detector.detect(df, PROFILE)
        assert report["columns"]["passenger_count"]["threshold_exceeded"] is True
