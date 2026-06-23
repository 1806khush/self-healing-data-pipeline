"""
tests/test_type_detector.py

Unit tests for src/detection/type_detector.py

Test strategy:
  1. Clean DataFrame         → passes, no issues
  2. Dollar strings          → "dollar" pattern detected
  3. Unit strings            → "units" pattern detected
  4. NA strings              → "na_string" pattern detected
  5. Dominant pattern        → correct pattern classified as dominant
  6. Broken batch fixtures   → broken_type_errors fails, clean passes
  7. Mixed batch             → multiple pattern types in same batch
  8. Severity scaling        → correct tier at different error rates
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.detection import type_detector

# ─────────────────────────────────────────────
# Minimal profile — only needs expected_dtypes
# ─────────────────────────────────────────────

PROFILE = {
    "schema": {
        "expected_dtypes": {
            "fare_amount":     "float64",
            "trip_distance":   "float64",
            "passenger_count": "float64",
            "total_amount":    "float64",
        }
    }
}

N = 1000

def _base_df() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    return pd.DataFrame({
        "fare_amount":     rng.uniform(2.5, 100, N),
        "trip_distance":   rng.uniform(0.1, 30,  N),
        "passenger_count": rng.integers(1, 6,    N).astype(float),
        "total_amount":    rng.uniform(3.0, 120, N),
    })


def _inject_strings(df: pd.DataFrame, col: str, strings, rate: float) -> pd.DataFrame:
    """Replace `rate` fraction of `col` with the given string(s)."""
    out = df.copy()
    out[col] = out[col].astype(object)
    rng = np.random.default_rng(42)
    idx = rng.choice(N, size=int(N * rate), replace=False)
    if isinstance(strings, str):
        out.loc[idx, col] = strings
    else:
        chosen = rng.choice(strings, size=len(idx))
        out.loc[idx, col] = chosen
    return out


# ─────────────────────────────────────────────
# Test 1 — Clean data passes
# ─────────────────────────────────────────────

class TestCleanData:
    def test_passes(self):
        df = _base_df()
        r = type_detector.detect(df, PROFILE, batch_id="clean")
        assert r["passed"] is True

    def test_no_issues(self):
        df = _base_df()
        r = type_detector.detect(df, PROFILE)
        assert len(r["issues"]) == 0

    def test_zero_unparseable(self):
        df = _base_df()
        r = type_detector.detect(df, PROFILE)
        assert r["summary"]["total_unparseable"] == 0

    def test_all_pattern_totals_zero(self):
        df = _base_df()
        r = type_detector.detect(df, PROFILE)
        for pat, cnt in r["summary"]["pattern_totals"].items():
            assert cnt == 0, f"pattern {pat} should be 0"


# ─────────────────────────────────────────────
# Test 2 — Dollar strings ("$12.50")
# ─────────────────────────────────────────────

class TestDollarPattern:
    def test_dollar_detected(self):
        df = _inject_strings(_base_df(), "fare_amount", "$7.20", 0.20)
        r = type_detector.detect(df, PROFILE)
        assert r["passed"] is False

    def test_dollar_classified(self):
        df = _inject_strings(_base_df(), "fare_amount", "$7.20", 0.20)
        r = type_detector.detect(df, PROFILE)
        cr = r["columns"]["fare_amount"]
        assert cr["error_patterns"]["dollar"] > 0

    def test_dollar_dominant(self):
        df = _inject_strings(_base_df(), "fare_amount", "$7.20", 0.20)
        r = type_detector.detect(df, PROFILE)
        cr = r["columns"]["fare_amount"]
        assert cr["dominant_pattern"] == "dollar"

    def test_dollar_count_accurate(self):
        rate = 0.20
        df = _inject_strings(_base_df(), "fare_amount", "$7.20", rate)
        r = type_detector.detect(df, PROFILE)
        cr = r["columns"]["fare_amount"]
        assert cr["unparseable_count"] == pytest.approx(int(N * rate), abs=2)


# ─────────────────────────────────────────────
# Test 3 — Unit strings ("1.5 miles")
# ─────────────────────────────────────────────

class TestUnitsPattern:
    def test_units_detected(self):
        df = _inject_strings(_base_df(), "trip_distance", "1.50 miles", 0.15)
        r = type_detector.detect(df, PROFILE)
        assert r["passed"] is False

    def test_units_classified(self):
        df = _inject_strings(_base_df(), "trip_distance", "1.50 miles", 0.15)
        r = type_detector.detect(df, PROFILE)
        cr = r["columns"]["trip_distance"]
        assert cr["error_patterns"]["units"] > 0

    def test_units_dominant(self):
        df = _inject_strings(_base_df(), "trip_distance", "1.50 miles", 0.15)
        r = type_detector.detect(df, PROFILE)
        cr = r["columns"]["trip_distance"]
        assert cr["dominant_pattern"] == "units"


# ─────────────────────────────────────────────
# Test 4 — NA strings ("N/A", "null", etc.)
# ─────────────────────────────────────────────

class TestNaStringPattern:
    def test_na_string_detected(self):
        strings = ["N/A", "null", "missing", "--", "NULL"]
        df = _inject_strings(_base_df(), "total_amount", strings, 0.20)
        r = type_detector.detect(df, PROFILE)
        assert r["passed"] is False

    def test_na_string_classified(self):
        df = _inject_strings(_base_df(), "total_amount", "N/A", 0.20)
        r = type_detector.detect(df, PROFILE)
        cr = r["columns"]["total_amount"]
        assert cr["error_patterns"]["na_string"] > 0

    def test_na_string_dominant(self):
        df = _inject_strings(_base_df(), "total_amount", "N/A", 0.20)
        r = type_detector.detect(df, PROFILE)
        cr = r["columns"]["total_amount"]
        assert cr["dominant_pattern"] == "na_string"


# ─────────────────────────────────────────────
# Test 5 — Pattern dominance
# ─────────────────────────────────────────────

class TestPatternDominance:
    def test_dollar_dominates_over_few_na(self):
        df = _base_df()
        df["fare_amount"] = df["fare_amount"].astype(object)
        rng = np.random.default_rng(42)
        idx = rng.choice(N, size=200, replace=False)
        df.loc[idx[:180], "fare_amount"] = "$7.20"   # 180 dollar
        df.loc[idx[180:], "fare_amount"] = "N/A"     # 20 na_string
        r = type_detector.detect(df, PROFILE)
        assert r["columns"]["fare_amount"]["dominant_pattern"] == "dollar"

    def test_units_dominates(self):
        df = _base_df()
        df["trip_distance"] = df["trip_distance"].astype(object)
        rng = np.random.default_rng(42)
        idx = rng.choice(N, size=150, replace=False)
        df.loc[idx, "trip_distance"] = "1.50 miles"
        r = type_detector.detect(df, PROFILE)
        assert r["columns"]["trip_distance"]["dominant_pattern"] == "units"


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

    def _load(self, fname: str) -> pd.DataFrame:
        path = self.BROKEN_DIR / fname
        cols = pd.read_csv(path, nrows=0).columns
        parse = [c for c in ["tpep_pickup_datetime", "tpep_dropoff_datetime"] if c in cols]
        return pd.read_csv(path, parse_dates=parse)

    def test_clean_sample_passes(self):
        df = self._load("clean_sample.csv")
        r = type_detector.detect(df, self.FULL_PROFILE, batch_id="clean_sample")
        assert r["passed"] is True

    def test_broken_type_errors_fails(self):
        df = self._load("broken_type_errors.csv")
        r = type_detector.detect(df, self.FULL_PROFILE, batch_id="broken_type_errors")
        assert r["passed"] is False

    def test_broken_type_errors_correct_columns(self):
        """broken_type_errors corrupts fare_amount, trip_distance, total_amount."""
        df = self._load("broken_type_errors.csv")
        r = type_detector.detect(df, self.FULL_PROFILE, batch_id="broken_type_errors")
        flagged = {i["column"] for i in r["issues"]}
        assert "fare_amount"   in flagged
        assert "trip_distance" in flagged
        assert "total_amount"  in flagged

    def test_broken_type_errors_patterns(self):
        """fare_amount → dollar, trip_distance → units, total_amount → na_string."""
        df = self._load("broken_type_errors.csv")
        r = type_detector.detect(df, self.FULL_PROFILE, batch_id="broken_type_errors")
        assert r["columns"]["fare_amount"]["dominant_pattern"]   == "dollar"
        assert r["columns"]["trip_distance"]["dominant_pattern"] == "units"
        assert r["columns"]["total_amount"]["dominant_pattern"]  == "na_string"

    def test_broken_nulls_passes_type_check(self):
        """broken_nulls only injects true NaNs — type detector should pass."""
        df = self._load("broken_nulls.csv")
        r = type_detector.detect(df, self.FULL_PROFILE, batch_id="broken_nulls")
        assert r["passed"] is True

    def test_broken_outliers_passes_type_check(self):
        """broken_outliers only injects extreme numbers — type detector should pass."""
        df = self._load("broken_outliers.csv")
        r = type_detector.detect(df, self.FULL_PROFILE, batch_id="broken_outliers")
        assert r["passed"] is True

    def test_broken_mixed_heavy_fails(self):
        df = self._load("broken_mixed_heavy.csv")
        r = type_detector.detect(df, self.FULL_PROFILE, batch_id="broken_mixed_heavy")
        assert r["passed"] is False


# ─────────────────────────────────────────────
# Test 7 — Multiple corrupted columns in one batch
# ─────────────────────────────────────────────

class TestMultipleColumns:
    def test_two_columns_flagged(self):
        df = _base_df()
        df = _inject_strings(df, "fare_amount",   "$7.20",     0.20)
        df = _inject_strings(df, "trip_distance", "1.50 miles", 0.15)
        r = type_detector.detect(df, PROFILE)
        flagged = {i["column"] for i in r["issues"]}
        assert "fare_amount"   in flagged
        assert "trip_distance" in flagged

    def test_summary_counts_both(self):
        df = _base_df()
        df = _inject_strings(df, "fare_amount",   "$7.20",     0.20)
        df = _inject_strings(df, "trip_distance", "1.50 miles", 0.15)
        r = type_detector.detect(df, PROFILE)
        assert r["summary"]["columns_with_errors"] >= 2


# ─────────────────────────────────────────────
# Test 8 — Severity scaling
# ─────────────────────────────────────────────

class TestSeverityScaling:
    def _report_at_rate(self, rate: float) -> dict:
        df = _inject_strings(_base_df(), "fare_amount", "$7.20", rate)
        return type_detector.detect(df, PROFILE)

    def test_low_severity(self):
        r = self._report_at_rate(0.005)
        issues = [i for i in r["issues"] if i["column"] == "fare_amount"]
        assert issues[0]["severity"] == "low"

    def test_medium_severity(self):
        r = self._report_at_rate(0.03)
        issues = [i for i in r["issues"] if i["column"] == "fare_amount"]
        assert issues[0]["severity"] == "medium"

    def test_high_severity(self):
        r = self._report_at_rate(0.10)
        issues = [i for i in r["issues"] if i["column"] == "fare_amount"]
        assert issues[0]["severity"] == "high"

    def test_critical_severity(self):
        r = self._report_at_rate(0.25)
        issues = [i for i in r["issues"] if i["column"] == "fare_amount"]
        assert issues[0]["severity"] == "critical"
