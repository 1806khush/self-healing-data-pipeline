"""
src/detection/null_detector.py

Dedicated null detection — goes beyond a simple null-rate threshold check.

Detects two categories of null-like values:
  1. True nulls     — actual NaN / None / pd.NA in the DataFrame
  2. Encoded nulls  — strings like "N/A", "null", "missing", "--" that are
                      read as object dtype but semantically represent missing data

Both categories contribute to the total null rate checked against the baseline profile.

Output schema (returned by detect()):
{
    "check_name":  "null_detection",
    "batch_id":    str,
    "passed":      bool,
    "columns": {
        col_name: {
            "true_null_count":    int,
            "encoded_null_count": int,
            "total_null_count":   int,
            "true_null_pct":      float,
            "encoded_null_pct":   float,
            "total_null_pct":     float,
            "threshold":          float,    # max allowed % from baseline profile
            "threshold_exceeded": bool,
            "severity":           str,      # "low" | "medium" | "high" | "critical"
            "encoded_patterns":   [str],    # which encoded-null strings were found
            "status":             str       # "clean" | "warn" | "fail"
        }
    },
    "issues": [                             # same schema as rules.py for compatibility
        {
            "column":        str,
            "issue_type":    str,           # "null_rate_exceeded" | "encoded_nulls_found"
            "severity":      str,
            "expected":      str,
            "actual":        str,
            "rows_affected": int,
            "pct_affected":  float
        }
    ],
    "summary": {
        "total_columns_checked": int,
        "columns_with_issues":   int,
        "total_true_nulls":      int,
        "total_encoded_nulls":   int,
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
# Encoded-null string catalogue
# ─────────────────────────────────────────────

_ENCODED_NULL_STRINGS: frozenset[str] = frozenset({
    # Case-insensitive variants handled via .lower() comparison
    "n/a", "na", "null", "none", "nil", "missing",
    "nan", "unknown", "--", "-", "not available",
    "not applicable", "#n/a", "#null!", "n.a.", "",
})


def _is_encoded_null(val: object) -> bool:
    """Return True if val is a string that represents a null-like value."""
    if not isinstance(val, str):
        return False
    return val.strip().lower() in _ENCODED_NULL_STRINGS


# ─────────────────────────────────────────────
# Severity helper (same thresholds as rules.py)
# ─────────────────────────────────────────────

def _severity(pct: float, threshold_pct: float = 0.0) -> str:
    """
    Assign severity from the percentage of affected rows.
    Mirrors the logic in rules._severity() for consistency.
    """
    if pct > 20 or (threshold_pct == 0 and pct > 10):
        return "critical"
    if pct > 5:
        return "high"
    if pct >= 1:
        return "medium"
    return "low"


# ─────────────────────────────────────────────
# Core detector
# ─────────────────────────────────────────────

def detect(
    df: pd.DataFrame,
    profile: dict,
    batch_id: str | None = None,
) -> dict:
    """
    Run null detection on a DataFrame.

    Args:
        df:       Batch to inspect
        profile:  Baseline profile dict (loaded from config/baseline_profile.json)
        batch_id: Optional identifier for the batch

    Returns:
        Structured detection report (see module docstring for schema)
    """
    batch_id  = batch_id or f"batch_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"
    thresholds: dict[str, float] = profile["null_thresholds"]["columns"]
    n = len(df)

    column_reports: dict[str, dict] = {}
    issues: list[dict] = []

    for col, max_pct in thresholds.items():
        if col not in df.columns:
            continue

        series = df[col]

        # ── True nulls (NaN / None / pd.NA) ──
        true_null_count = int(series.isna().sum())
        true_null_pct   = true_null_count / n * 100 if n > 0 else 0.0

        # ── Encoded nulls (strings like "N/A", "null", …) ──
        if series.dtype == object:
            encoded_mask        = series.apply(_is_encoded_null)
            encoded_null_count  = int(encoded_mask.sum())
            encoded_patterns    = sorted(
                series[encoded_mask & series.notna()].str.strip().unique().tolist()
            )
        else:
            encoded_null_count = 0
            encoded_patterns   = []

        encoded_null_pct  = encoded_null_count / n * 100 if n > 0 else 0.0
        total_null_count  = true_null_count + encoded_null_count
        total_null_pct    = total_null_count / n * 100 if n > 0 else 0.0

        threshold_exceeded = total_null_pct > max_pct

        if threshold_exceeded:
            sev    = _severity(total_null_pct, max_pct)
            status = "fail"
        elif encoded_null_count > 0:
            sev    = "low"
            status = "warn"
        else:
            sev    = "low"
            status = "clean"

        column_reports[col] = {
            "true_null_count":    true_null_count,
            "encoded_null_count": encoded_null_count,
            "total_null_count":   total_null_count,
            "true_null_pct":      round(true_null_pct, 4),
            "encoded_null_pct":   round(encoded_null_pct, 4),
            "total_null_pct":     round(total_null_pct, 4),
            "threshold":          max_pct,
            "threshold_exceeded": threshold_exceeded,
            "severity":           sev,
            "encoded_patterns":   encoded_patterns,
            "status":             status,
        }

        # Build issues list (compatible with rules.py schema)
        if threshold_exceeded:
            issues.append({
                "column":        col,
                "issue_type":    "null_rate_exceeded",
                "severity":      sev,
                "expected":      f"<= {max_pct:.1f}%",
                "actual":        f"{total_null_pct:.3f}%  ({total_null_count:,} rows)",
                "rows_affected": total_null_count,
                "pct_affected":  round(total_null_pct, 4),
            })

        if encoded_null_count > 0 and not threshold_exceeded:
            issues.append({
                "column":        col,
                "issue_type":    "encoded_nulls_found",
                "severity":      "low",
                "expected":      "no encoded null strings",
                "actual":        (
                    f"{encoded_null_count:,} rows with "
                    f"encoded nulls: {encoded_patterns[:5]}"
                ),
                "rows_affected": encoded_null_count,
                "pct_affected":  round(encoded_null_pct, 4),
            })

    # ── Summary ──
    sev_counts = {s: 0 for s in ("critical", "high", "medium", "low")}
    for issue in issues:
        sev_counts[issue["severity"]] += 1

    summary = {
        "total_columns_checked": len(column_reports),
        "columns_with_issues":   sum(
            1 for r in column_reports.values() if r["status"] != "clean"
        ),
        "total_true_nulls":    sum(r["true_null_count"]    for r in column_reports.values()),
        "total_encoded_nulls": sum(r["encoded_null_count"] for r in column_reports.values()),
        **sev_counts,
    }

    passed = all(not r["threshold_exceeded"] for r in column_reports.values())

    return {
        "check_name": "null_detection",
        "batch_id":   batch_id,
        "passed":     passed,
        "columns":    column_reports,
        "issues":     issues,
        "summary":    summary,
    }


# ─────────────────────────────────────────────
# Pretty printer
# ─────────────────────────────────────────────

def print_report(report: dict) -> None:
    """Print a human-readable null detection report."""
    status = "✅ PASSED" if report["passed"] else "❌ FAILED"
    s = report["summary"]
    print(f"\n{'='*65}")
    print(f"  Null Detection — {report['batch_id']}")
    print(f"  Status : {status}")
    print(f"  Columns checked : {s['total_columns_checked']}")
    print(f"  Columns with issues : {s['columns_with_issues']}")
    print(f"  True nulls : {s['total_true_nulls']:,}   "
          f"Encoded nulls : {s['total_encoded_nulls']:,}")
    print(f"{'='*65}")

    sev_icon = {"critical": "🔴", "high": "🟠", "medium": "🟡", "low": "🔵", "clean": "✓"}

    for col, r in report["columns"].items():
        if r["status"] == "clean":
            continue
        icon = sev_icon.get(r["severity"], "•")
        print(f"\n  {icon} {col}  [{r['severity'].upper()}]  status={r['status']}")
        print(f"      true nulls    : {r['true_null_count']:>6,}  ({r['true_null_pct']:.2f}%)")
        print(f"      encoded nulls : {r['encoded_null_count']:>6,}  ({r['encoded_null_pct']:.2f}%)")
        print(f"      total         : {r['total_null_count']:>6,}  ({r['total_null_pct']:.2f}%)"
              f"  threshold={r['threshold']:.1f}%")
        if r["encoded_patterns"]:
            print(f"      patterns      : {r['encoded_patterns']}")
