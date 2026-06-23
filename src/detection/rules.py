"""
src/detection/rules.py

Rule-based data validation module.
Each check function returns a structured dict — not print statements.
This is the module the Monitor agent will call.

Output schema per check:
{
    "check_name": str,
    "passed": bool,
    "issues": [
        {
            "column": str,
            "issue_type": str,
            "severity": str,       # "low" | "medium" | "high" | "critical"
            "expected": str,
            "actual": str,
            "rows_affected": int,
            "pct_affected": float
        }
    ]
}
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


# ─────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────

def _severity(rows_affected: int, total_rows: int, threshold_pct: float = 0.0) -> str:
    """Assign severity based on proportion of rows affected."""
    pct = rows_affected / total_rows * 100 if total_rows > 0 else 0
    if pct > 20 or (threshold_pct == 0 and pct > 10):
        return "critical"
    if pct > 5:
        return "high"
    if pct > 1 or rows_affected > 100:
        return "medium"
    return "low"


def _issue(column: str, issue_type: str, expected: str, actual: str,
           rows_affected: int, total_rows: int, threshold_pct: float = 0.0) -> dict:
    return {
        "column":        column,
        "issue_type":    issue_type,
        "severity":      _severity(rows_affected, total_rows, threshold_pct),
        "expected":      expected,
        "actual":        actual,
        "rows_affected": int(rows_affected),
        "pct_affected":  round(rows_affected / total_rows * 100, 4) if total_rows > 0 else 0.0,
    }


# ─────────────────────────────────────────────
# Check 1 — Schema
# ─────────────────────────────────────────────

def check_schema(df: pd.DataFrame, profile: dict) -> dict:
    """
    Verify that all expected columns are present and no unexpected columns exist.
    Missing columns are CRITICAL (downstream checks will crash).
    Extra columns are LOW (harmless but worth noting).
    """
    expected = set(profile["schema"]["expected_columns"])
    actual   = set(df.columns.tolist())
    missing  = expected - actual
    extra    = actual - expected
    issues   = []
    n        = len(df)

    for col in sorted(missing):
        issues.append(_issue(
            column        = col,
            issue_type    = "missing_column",
            expected      = "present",
            actual        = "absent",
            rows_affected = n,
            total_rows    = n,
        ))
        # Force critical for missing columns
        issues[-1]["severity"] = "critical"

    for col in sorted(extra):
        issues.append({
            "column":        col,
            "issue_type":    "extra_column",
            "severity":      "low",
            "expected":      "not present",
            "actual":        "present",
            "rows_affected": 0,
            "pct_affected":  0.0,
        })

    return {"check_name": "schema", "passed": len(missing) == 0, "issues": issues}


# ─────────────────────────────────────────────
# Check 2 — Data Types
# ─────────────────────────────────────────────

def check_dtypes(df: pd.DataFrame, profile: dict) -> dict:
    """
    Check that each column's dtype roughly matches the expected dtype family.
    We check families (numeric, datetime, string) rather than exact types
    because parquet can produce int32 vs int64 etc.
    """
    expected_dtypes = profile["schema"]["expected_dtypes"]
    issues = []
    n = len(df)

    FAMILY = {
        "int32": "numeric", "int64": "numeric", "float32": "numeric",
        "float64": "numeric", "int8": "numeric", "int16": "numeric",
        "uint8": "numeric", "uint16": "numeric", "uint32": "numeric",
        "uint64": "numeric",
        "datetime64": "datetime", "datetime64[us]": "datetime",
        "datetime64[ns]": "datetime",
        "object": "string", "str": "string", "string": "string",
        "bool": "bool",
    }

    for col, exp_dtype in expected_dtypes.items():
        if col not in df.columns:
            continue  # already caught by check_schema
        actual_dtype = str(df[col].dtype)
        exp_family   = FAMILY.get(exp_dtype, exp_dtype)
        act_family   = FAMILY.get(actual_dtype, actual_dtype)

        # datetime special case — pandas shows "datetime64[us]" etc.
        if exp_family == "datetime" and "datetime" in actual_dtype:
            continue
        if exp_family != act_family:
            # Count rows that can't be coerced
            bad_rows = 0
            if exp_family == "numeric":
                bad_rows = pd.to_numeric(df[col], errors="coerce").isna().sum() - df[col].isna().sum()
                bad_rows = max(0, int(bad_rows))
            else:
                bad_rows = n  # whole column is wrong type

            issues.append(_issue(
                column        = col,
                issue_type    = "wrong_dtype",
                expected      = f"{exp_dtype} ({exp_family})",
                actual        = f"{actual_dtype} ({act_family})",
                rows_affected = bad_rows if bad_rows > 0 else n,
                total_rows    = n,
            ))

    return {"check_name": "dtypes", "passed": len(issues) == 0, "issues": issues}


# ─────────────────────────────────────────────
# Check 3 — Null Rates
# ─────────────────────────────────────────────

def check_null_rates(df: pd.DataFrame, profile: dict) -> dict:
    """
    Check that null rates do not exceed the threshold defined in the baseline profile.
    """
    thresholds = profile["null_thresholds"]["columns"]
    issues = []
    n = len(df)

    for col, max_pct in thresholds.items():
        if col not in df.columns:
            continue
        null_count = int(df[col].isna().sum())
        null_pct   = null_count / n * 100 if n > 0 else 0.0
        if null_pct > max_pct:
            issues.append(_issue(
                column        = col,
                issue_type    = "null_rate_exceeded",
                expected      = f"<= {max_pct:.1f}%",
                actual        = f"{null_pct:.3f}%  ({null_count:,} rows)",
                rows_affected = null_count,
                total_rows    = n,
                threshold_pct = max_pct,
            ))

    return {"check_name": "null_rates", "passed": len(issues) == 0, "issues": issues}


# ─────────────────────────────────────────────
# Check 4 — Value Ranges
# ─────────────────────────────────────────────

def check_value_ranges(df: pd.DataFrame, profile: dict) -> dict:
    """
    Check that numeric values fall within the business-rule ranges in the baseline profile.
    """
    ranges = profile["value_ranges"]["columns"]
    issues = []
    n = len(df)

    for col, bounds in ranges.items():
        if col not in df.columns:
            continue
        series = pd.to_numeric(df[col], errors="coerce").dropna()
        if series.empty:
            continue

        lo, hi = bounds["min"], bounds["max"]
        below = int((series < lo).sum())
        above = int((series > hi).sum())

        if below > 0:
            issues.append(_issue(
                column        = col,
                issue_type    = "below_minimum",
                expected      = f">= {lo}",
                actual        = f"min = {series.min():.4f}  ({below:,} rows below)",
                rows_affected = below,
                total_rows    = n,
            ))
        if above > 0:
            issues.append(_issue(
                column        = col,
                issue_type    = "above_maximum",
                expected      = f"<= {hi}",
                actual        = f"max = {series.max():.4f}  ({above:,} rows above)",
                rows_affected = above,
                total_rows    = n,
            ))

    return {"check_name": "value_ranges", "passed": len(issues) == 0, "issues": issues}


# ─────────────────────────────────────────────
# Check 5 — Valid Categories
# ─────────────────────────────────────────────

def check_categories(df: pd.DataFrame, profile: dict) -> dict:
    """
    Check that categorical columns contain only the values defined in the baseline profile.
    """
    valid_cats = profile["valid_categories"]["columns"]
    issues = []
    n = len(df)

    for col, valid_values in valid_cats.items():
        if col not in df.columns:
            continue
        # Normalise to strings for comparison
        valid_set = set(str(v) for v in valid_values)
        actual_vals = df[col].dropna().astype(str)
        invalid_mask = ~actual_vals.isin(valid_set)
        bad_count = int(invalid_mask.sum())

        if bad_count > 0:
            bad_sample = sorted(actual_vals[invalid_mask].unique().tolist())[:10]
            issues.append(_issue(
                column        = col,
                issue_type    = "invalid_category",
                expected      = f"one of {valid_values}",
                actual        = f"{bad_count:,} rows with invalid values: {bad_sample}",
                rows_affected = bad_count,
                total_rows    = n,
            ))

    return {"check_name": "categories", "passed": len(issues) == 0, "issues": issues}


# ─────────────────────────────────────────────
# Check 6 — Datetime Rules
# ─────────────────────────────────────────────

def check_datetimes(df: pd.DataFrame, profile: dict) -> dict:
    """
    Check datetime columns for impossible values:
    - Pickup before earliest valid date (2009-01-01)
    - Dropoff before pickup
    """
    issues = []
    n = len(df)

    pickup_col  = "tpep_pickup_datetime"
    dropoff_col = "tpep_dropoff_datetime"

    if pickup_col in df.columns:
        earliest = pd.Timestamp(profile["datetime_rules"][pickup_col]["earliest_valid"])
        bad = int((df[pickup_col] < earliest).sum())
        if bad > 0:
            issues.append(_issue(
                column        = pickup_col,
                issue_type    = "datetime_too_early",
                expected      = f">= {earliest.date()}",
                actual        = f"{bad:,} rows before {earliest.date()}",
                rows_affected = bad,
                total_rows    = n,
            ))

    if pickup_col in df.columns and dropoff_col in df.columns:
        bad = int((df[dropoff_col] < df[pickup_col]).sum())
        if bad > 0:
            issues.append(_issue(
                column        = dropoff_col,
                issue_type    = "dropoff_before_pickup",
                expected      = f"{dropoff_col} >= {pickup_col}",
                actual        = f"{bad:,} rows where dropoff < pickup",
                rows_affected = bad,
                total_rows    = n,
            ))

    return {"check_name": "datetimes", "passed": len(issues) == 0, "issues": issues}


# ─────────────────────────────────────────────
# Master runner
# ─────────────────────────────────────────────

def run_all_checks(
    df: pd.DataFrame,
    profile: dict,
    batch_id: str | None = None,
) -> dict:
    """
    Run all 6 checks and return a single structured report.
    This is the entry point for the Monitor agent.

    Returns:
    {
        "batch_id": str,
        "timestamp": str (ISO 8601),
        "total_rows": int,
        "overall_passed": bool,
        "checks": { "schema": {...}, "dtypes": {...}, ... },
        "issue_summary": {
            "total_issues": int,
            "critical": int, "high": int, "medium": int, "low": int
        }
    }
    """
    batch_id  = batch_id or f"batch_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"
    timestamp = datetime.now(timezone.utc).isoformat()

    checks = {
        "schema":       check_schema(df, profile),
        "dtypes":       check_dtypes(df, profile),
        "null_rates":   check_null_rates(df, profile),
        "value_ranges": check_value_ranges(df, profile),
        "categories":   check_categories(df, profile),
        "datetimes":    check_datetimes(df, profile),
    }

    all_issues = [
        issue
        for check in checks.values()
        for issue in check["issues"]
    ]

    summary = {
        "total_issues": len(all_issues),
        "critical": sum(1 for i in all_issues if i["severity"] == "critical"),
        "high":     sum(1 for i in all_issues if i["severity"] == "high"),
        "medium":   sum(1 for i in all_issues if i["severity"] == "medium"),
        "low":      sum(1 for i in all_issues if i["severity"] == "low"),
    }

    return {
        "batch_id":       batch_id,
        "timestamp":      timestamp,
        "total_rows":     len(df),
        "overall_passed": all(c["passed"] for c in checks.values()),
        "checks":         checks,
        "issue_summary":  summary,
    }


# ─────────────────────────────────────────────
# Pretty printer (for notebooks / debugging)
# ─────────────────────────────────────────────

def print_report(report: dict) -> None:
    """Print a human-readable summary of a run_all_checks report."""
    status = "✅ PASSED" if report["overall_passed"] else "❌ FAILED"
    s = report["issue_summary"]
    print(f"\n{'='*60}")
    print(f"  Batch:   {report['batch_id']}")
    print(f"  Rows:    {report['total_rows']:,}")
    print(f"  Status:  {status}")
    print(f"  Issues:  {s['total_issues']}  "
          f"[critical={s['critical']}  high={s['high']}  "
          f"medium={s['medium']}  low={s['low']}]")
    print(f"{'='*60}")

    for check_name, check in report["checks"].items():
        icon = "✓" if check["passed"] else "✗"
        print(f"\n  {icon} {check_name.upper()}")
        for issue in check["issues"]:
            sev_icon = {"critical": "🔴", "high": "🟠", "medium": "🟡", "low": "🔵"}.get(
                issue["severity"], "•"
            )
            print(f"      {sev_icon} [{issue['severity'].upper():8s}] "
                  f"{issue['column']} — {issue['issue_type']}")
            print(f"         expected : {issue['expected']}")
            print(f"         actual   : {issue['actual']}")
            print(f"         affected : {issue['rows_affected']:,} rows "
                  f"({issue['pct_affected']:.3f}%)")
