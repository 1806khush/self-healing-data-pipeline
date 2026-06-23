"""
src/detection/type_detector.py

Dedicated type-error detection — identifies columns where numeric values
have been serialised as strings, and classifies the error pattern.

Why this matters for agents:
  Different error patterns require different repair strategies:
    • "dollar"    → strip leading "$", cast to float
    • "units"     → strip trailing " miles" / " pax" etc., cast to float
    • "na_string" → treat as null, impute or drop
    • "other"     → flag for human review (unknown corruption)

Output schema (returned by detect()):
{
    "check_name": "type_error_detection",
    "batch_id":   str,
    "passed":     bool,
    "columns": {
        col_name: {
            "expected_dtype":    str,
            "actual_dtype":      str,
            "total_rows":        int,
            "unparseable_count": int,
            "unparseable_pct":   float,
            "error_patterns": {
                "dollar":    int,   # "$12.50" style
                "units":     int,   # "1.5 miles" style
                "na_string": int,   # "N/A", "null", "missing" etc.
                "other":     int    # unclassified
            },
            "dominant_pattern": str | None,
            "severity":         str,
            "sample_bad_values": [str]   # up to 5 examples
        }
    },
    "issues": [                          # rules.py-compatible issue records
        {
            "column":        str,
            "issue_type":    str,        # "wrong_dtype" | "unparseable_values"
            "severity":      str,
            "expected":      str,
            "actual":        str,
            "rows_affected": int,
            "pct_affected":  float
        }
    ],
    "summary": {
        "total_columns_checked": int,
        "columns_with_errors":   int,
        "total_unparseable":     int,
        "pattern_totals": {
            "dollar": int, "units": int, "na_string": int, "other": int
        },
        "critical": int, "high": int, "medium": int, "low": int
    }
}
"""

from __future__ import annotations

import re
from datetime import datetime, timezone

import numpy as np
import pandas as pd


# ─────────────────────────────────────────────
# Pattern matchers
# ─────────────────────────────────────────────

_CURRENCY_RE = re.compile(
    r"^\s*[\$£€¥]\s*[\d,]+\.?\d*\s*$"
)

_UNITS_RE = re.compile(
    r"^\s*[\d,]+\.?\d*\s*"
    r"(miles?|km|mi|pax|passengers?|usd|gbp|eur|units?|hrs?|hours?|mins?|"
    r"seconds?|secs?|lbs?|kg|g)\s*$",
    re.IGNORECASE,
)

_NA_STRINGS: frozenset[str] = frozenset({
    "n/a", "na", "null", "none", "nil", "missing",
    "nan", "unknown", "--", "-", "not available",
    "not applicable", "#n/a", "#null!", "n.a.", "",
})


def _classify(val: object) -> str | None:
    """
    Classify a single value as a known error pattern, or return None if it
    looks fine (numeric or parseable).

    Returns: "dollar" | "units" | "na_string" | "other" | None
    """
    if pd.isna(val):
        return None  # genuine NaN — null detector handles this
    if isinstance(val, (int, float)):
        return None  # numeric already
    s = str(val).strip()
    if not s:
        return "na_string"
    if s.lower() in _NA_STRINGS:
        return "na_string"
    if _CURRENCY_RE.match(s):
        return "dollar"
    if _UNITS_RE.match(s):
        return "units"
    # Last check: can it be coerced to float?
    try:
        float(s.replace(",", ""))
        return None
    except ValueError:
        return "other"


# ─────────────────────────────────────────────
# Severity (same thresholds as rules.py)
# ─────────────────────────────────────────────

def _severity(pct: float) -> str:
    if pct > 20:
        return "critical"
    if pct > 5:
        return "high"
    if pct >= 1:
        return "medium"
    return "low"


# ─────────────────────────────────────────────
# Numeric dtype families
# ─────────────────────────────────────────────

_NUMERIC_DTYPES = frozenset({
    "int8", "int16", "int32", "int64",
    "uint8", "uint16", "uint32", "uint64",
    "float16", "float32", "float64",
})

_NUMERIC_EXPECTED = frozenset({"int32", "int64", "float32", "float64"})


def _expected_is_numeric(dtype_str: str) -> bool:
    return dtype_str.lower() in _NUMERIC_EXPECTED


# ─────────────────────────────────────────────
# Core detector
# ─────────────────────────────────────────────

def detect(
    df: pd.DataFrame,
    profile: dict,
    batch_id: str | None = None,
) -> dict:
    """
    Run type-error detection on a DataFrame.

    Args:
        df:       Batch to inspect
        profile:  Baseline profile dict
        batch_id: Optional batch identifier

    Returns:
        Structured detection report (see module docstring for full schema)
    """
    batch_id       = batch_id or f"batch_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"
    expected_dtypes: dict[str, str] = profile["schema"]["expected_dtypes"]
    n = len(df)

    column_reports: dict[str, dict] = {}
    issues: list[dict] = []

    for col, exp_dtype in expected_dtypes.items():
        if col not in df.columns:
            continue
        if not _expected_is_numeric(exp_dtype):
            continue  # Only check columns expected to be numeric

        actual_dtype = str(df[col].dtype)

        # If the actual dtype is already numeric, nothing to do
        actual_is_numeric = actual_dtype.lower() in _NUMERIC_DTYPES
        if actual_is_numeric:
            column_reports[col] = _clean_report(col, exp_dtype, actual_dtype)
            continue

        # Column is object / string — inspect each value
        series = df[col]
        counts  = {"dollar": 0, "units": 0, "na_string": 0, "other": 0}
        bad_samples: list[str] = []

        for val in series:
            pattern = _classify(val)
            if pattern is not None:
                counts[pattern] += 1
                if len(bad_samples) < 5 and isinstance(val, str):
                    bad_samples.append(val)

        unparseable_count = sum(counts.values())
        unparseable_pct   = unparseable_count / n * 100 if n > 0 else 0.0

        dominant = (
            max(counts, key=counts.get) if unparseable_count > 0 else None
        )

        if unparseable_count == 0:
            column_reports[col] = _clean_report(col, exp_dtype, actual_dtype)
            continue

        sev = _severity(unparseable_pct)
        column_reports[col] = {
            "expected_dtype":    exp_dtype,
            "actual_dtype":      actual_dtype,
            "total_rows":        n,
            "unparseable_count": unparseable_count,
            "unparseable_pct":   round(unparseable_pct, 4),
            "error_patterns":    counts,
            "dominant_pattern":  dominant,
            "severity":          sev,
            "sample_bad_values": bad_samples,
        }

        issues.append({
            "column":        col,
            "issue_type":    "unparseable_values",
            "severity":      sev,
            "expected":      f"numeric ({exp_dtype})",
            "actual":        (
                f"{unparseable_count:,} unparseable values "
                f"({unparseable_pct:.2f}%)  dominant={dominant}  "
                f"samples={bad_samples[:3]}"
            ),
            "rows_affected": unparseable_count,
            "pct_affected":  round(unparseable_pct, 4),
        })

    # ── Summary ──
    cols_with_errors = sum(
        1 for r in column_reports.values() if r.get("unparseable_count", 0) > 0
    )
    total_unparseable = sum(
        r.get("unparseable_count", 0) for r in column_reports.values()
    )
    pattern_totals: dict[str, int] = {"dollar": 0, "units": 0, "na_string": 0, "other": 0}
    for r in column_reports.values():
        for pat, cnt in r.get("error_patterns", {}).items():
            pattern_totals[pat] += cnt

    sev_counts = {s: 0 for s in ("critical", "high", "medium", "low")}
    for issue in issues:
        sev_counts[issue["severity"]] += 1

    summary = {
        "total_columns_checked": len(column_reports),
        "columns_with_errors":   cols_with_errors,
        "total_unparseable":     total_unparseable,
        "pattern_totals":        pattern_totals,
        **sev_counts,
    }

    return {
        "check_name": "type_error_detection",
        "batch_id":   batch_id,
        "passed":     len(issues) == 0,
        "columns":    column_reports,
        "issues":     issues,
        "summary":    summary,
    }


def _clean_report(col: str, exp_dtype: str, actual_dtype: str) -> dict:
    return {
        "expected_dtype":    exp_dtype,
        "actual_dtype":      actual_dtype,
        "total_rows":        0,
        "unparseable_count": 0,
        "unparseable_pct":   0.0,
        "error_patterns":    {"dollar": 0, "units": 0, "na_string": 0, "other": 0},
        "dominant_pattern":  None,
        "severity":          "low",
        "sample_bad_values": [],
    }


# ─────────────────────────────────────────────
# Pretty printer
# ─────────────────────────────────────────────

def print_report(report: dict) -> None:
    """Print a human-readable type-error detection report."""
    status = "✅ PASSED" if report["passed"] else "❌ FAILED"
    s = report["summary"]
    print(f"\n{'='*65}")
    print(f"  Type-Error Detection — {report['batch_id']}")
    print(f"  Status  : {status}")
    print(f"  Columns checked        : {s['total_columns_checked']}")
    print(f"  Columns with errors    : {s['columns_with_errors']}")
    print(f"  Total unparseable rows : {s['total_unparseable']:,}")
    pt = s["pattern_totals"]
    print(f"  Patterns  dollar={pt['dollar']:,}  units={pt['units']:,}  "
          f"na_string={pt['na_string']:,}  other={pt['other']:,}")
    print(f"{'='*65}")

    sev_icon = {"critical": "🔴", "high": "🟠", "medium": "🟡", "low": "🔵"}

    for col, r in report["columns"].items():
        if r.get("unparseable_count", 0) == 0:
            continue
        icon = sev_icon.get(r["severity"], "•")
        ep = r["error_patterns"]
        print(f"\n  {icon} {col}  [{r['severity'].upper()}]")
        print(f"      dtype expected : {r['expected_dtype']}   actual : {r['actual_dtype']}")
        print(f"      unparseable    : {r['unparseable_count']:,}  ({r['unparseable_pct']:.2f}%)")
        print(f"      patterns       : dollar={ep['dollar']:,}  units={ep['units']:,}  "
              f"na_string={ep['na_string']:,}  other={ep['other']:,}")
        print(f"      dominant       : {r['dominant_pattern']}")
        if r["sample_bad_values"]:
            print(f"      samples        : {r['sample_bad_values']}")
