"""
src/detection/outlier_detector.py

Outlier / out-of-range detection — two complementary methods:

  1. Business-rule violations  — values outside the min/max bounds defined in
                                  the baseline profile (hard constraints).
     e.g. fare_amount < 0, passenger_count > 6, trip_distance > 100

  2. Statistical outliers      — values beyond Q3 + 1.5×IQR or below Q1 − 1.5×IQR
                                  (soft signal, informational only — not flagged as failures
                                   unless they also violate business rules).

Design decision:
  "passed" is determined solely by business-rule violations.
  Statistical outliers are reported as severity="low" advisory issues so the
  Diagnoser agent has extra context, but they do not cause a batch to fail.

Output schema (returned by detect()):
{
    "check_name": "outlier_detection",
    "batch_id":   str,
    "passed":     bool,      # False if any business-rule violation exists
    "columns": {
        col_name: {
            "total_rows":         int,
            "numeric_rows":       int,   # rows that parsed to float (excludes NaN/strings)
            "range_min":          float, # baseline min
            "range_max":          float, # baseline max
            "actual_min":         float,
            "actual_max":         float,
            "below_min_count":    int,
            "above_max_count":    int,
            "below_min_pct":      float,
            "above_max_pct":      float,
            "iqr_outlier_count":  int,   # statistical outliers (advisory)
            "iqr_outlier_pct":    float,
            "q1": float, "q3": float, "iqr": float,
            "severity":           str,
            "has_violation":      bool
        }
    },
    "issues": [
        {
            "column":        str,
            "issue_type":    str,   # "below_minimum" | "above_maximum" | "statistical_outlier"
            "severity":      str,
            "expected":      str,
            "actual":        str,
            "rows_affected": int,
            "pct_affected":  float
        }
    ],
    "summary": {
        "total_columns_checked":  int,
        "columns_with_violations": int,
        "total_range_violations": int,
        "total_iqr_outliers":     int,
        "critical": int, "high": int, "medium": int, "low": int
    }
}
"""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pandas as pd


# ─────────────────────────────────────────────
# Severity (same thresholds as other detectors)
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
# Core detector
# ─────────────────────────────────────────────

def detect(
    df: pd.DataFrame,
    profile: dict,
    batch_id: str | None = None,
    include_iqr: bool = True,
) -> dict:
    """
    Run outlier detection on a DataFrame.

    Args:
        df:          Batch to inspect
        profile:     Baseline profile dict
        batch_id:    Optional batch identifier
        include_iqr: Whether to compute IQR-based statistical outliers (default True)

    Returns:
        Structured detection report (see module docstring for schema)
    """
    batch_id = batch_id or f"batch_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"
    ranges: dict[str, dict] = profile["value_ranges"]["columns"]
    n = len(df)

    column_reports: dict[str, dict] = {}
    issues: list[dict] = []

    for col, bounds in ranges.items():
        if col not in df.columns:
            continue

        # Coerce to numeric (handles object-dtype columns with string injections)
        series = pd.to_numeric(df[col], errors="coerce")
        numeric_series = series.dropna()

        if numeric_series.empty:
            continue

        lo: float = bounds["min"]
        hi: float = bounds["max"]

        actual_min = float(numeric_series.min())
        actual_max = float(numeric_series.max())

        # ── Business-rule violations ──
        below_mask = numeric_series < lo
        above_mask = numeric_series > hi
        below_count = int(below_mask.sum())
        above_count = int(above_mask.sum())
        below_pct   = below_count / n * 100
        above_pct   = above_count / n * 100

        # ── IQR statistical outliers ──
        iqr_count = 0
        iqr_pct   = 0.0
        q1 = q3 = iqr = float("nan")

        if include_iqr and len(numeric_series) >= 4:
            q1  = float(numeric_series.quantile(0.25))
            q3  = float(numeric_series.quantile(0.75))
            iqr = q3 - q1
            if iqr > 0:
                lower_fence = q1 - 1.5 * iqr
                upper_fence = q3 + 1.5 * iqr
                iqr_mask  = (numeric_series < lower_fence) | (numeric_series > upper_fence)
                iqr_count = int(iqr_mask.sum())
                iqr_pct   = iqr_count / n * 100

        has_violation = below_count > 0 or above_count > 0

        # Determine column-level severity (worst of below/above)
        sev_below = _severity(below_pct) if below_count > 0 else "low"
        sev_above = _severity(above_pct) if above_count > 0 else "low"
        sev_order = ["low", "medium", "high", "critical"]
        col_sev = sev_order[max(sev_order.index(sev_below), sev_order.index(sev_above))]

        column_reports[col] = {
            "total_rows":        n,
            "numeric_rows":      len(numeric_series),
            "range_min":         lo,
            "range_max":         hi,
            "actual_min":        actual_min,
            "actual_max":        actual_max,
            "below_min_count":   below_count,
            "above_max_count":   above_count,
            "below_min_pct":     round(below_pct, 4),
            "above_max_pct":     round(above_pct, 4),
            "iqr_outlier_count": iqr_count,
            "iqr_outlier_pct":   round(iqr_pct, 4),
            "q1":  round(q1,  4) if not np.isnan(q1)  else None,
            "q3":  round(q3,  4) if not np.isnan(q3)  else None,
            "iqr": round(iqr, 4) if not np.isnan(iqr) else None,
            "severity":      col_sev if has_violation else "low",
            "has_violation": has_violation,
        }

        # ── Build issues ──
        if below_count > 0:
            issues.append({
                "column":        col,
                "issue_type":    "below_minimum",
                "severity":      _severity(below_pct),
                "expected":      f">= {lo}",
                "actual":        f"min = {actual_min:.4f}  ({below_count:,} rows below)",
                "rows_affected": below_count,
                "pct_affected":  round(below_pct, 4),
            })

        if above_count > 0:
            issues.append({
                "column":        col,
                "issue_type":    "above_maximum",
                "severity":      _severity(above_pct),
                "expected":      f"<= {hi}",
                "actual":        f"max = {actual_max:.4f}  ({above_count:,} rows above)",
                "rows_affected": above_count,
                "pct_affected":  round(above_pct, 4),
            })

        # IQR outliers are advisory — severity always "low"
        if include_iqr and iqr_count > 0 and not has_violation:
            issues.append({
                "column":        col,
                "issue_type":    "statistical_outlier",
                "severity":      "low",
                "expected":      f"within [{q1 - 1.5*iqr:.2f}, {q3 + 1.5*iqr:.2f}] (IQR fence)",
                "actual":        f"{iqr_count:,} values outside IQR fence ({iqr_pct:.2f}%)",
                "rows_affected": iqr_count,
                "pct_affected":  round(iqr_pct, 4),
            })

    # ── Summary ──
    cols_with_violations = sum(1 for r in column_reports.values() if r["has_violation"])
    total_range = sum(
        r["below_min_count"] + r["above_max_count"] for r in column_reports.values()
    )
    total_iqr = sum(r["iqr_outlier_count"] for r in column_reports.values())

    sev_counts = {s: 0 for s in ("critical", "high", "medium", "low")}
    for issue in issues:
        sev_counts[issue["severity"]] += 1

    return {
        "check_name": "outlier_detection",
        "batch_id":   batch_id,
        "passed":     cols_with_violations == 0,
        "columns":    column_reports,
        "issues":     issues,
        "summary": {
            "total_columns_checked":   len(column_reports),
            "columns_with_violations": cols_with_violations,
            "total_range_violations":  total_range,
            "total_iqr_outliers":      total_iqr,
            **sev_counts,
        },
    }


# ─────────────────────────────────────────────
# Pretty printer
# ─────────────────────────────────────────────

def print_report(report: dict) -> None:
    """Print a human-readable outlier detection report."""
    status = "✅ PASSED" if report["passed"] else "❌ FAILED"
    s = report["summary"]
    print(f"\n{'='*65}")
    print(f"  Outlier Detection — {report['batch_id']}")
    print(f"  Status  : {status}")
    print(f"  Columns checked          : {s['total_columns_checked']}")
    print(f"  Columns with violations  : {s['columns_with_violations']}")
    print(f"  Total range violations   : {s['total_range_violations']:,}")
    print(f"  Total IQR outliers       : {s['total_iqr_outliers']:,}  (advisory)")
    print(f"{'='*65}")

    sev_icon = {"critical": "🔴", "high": "🟠", "medium": "🟡", "low": "🔵"}

    for col, r in report["columns"].items():
        if not r["has_violation"] and r["iqr_outlier_count"] == 0:
            continue
        icon = sev_icon.get(r["severity"], "•")
        print(f"\n  {icon} {col}  [{r['severity'].upper()}]")
        print(f"      allowed range : [{r['range_min']}, {r['range_max']}]")
        print(f"      actual range  : [{r['actual_min']:.4f}, {r['actual_max']:.4f}]")
        if r["below_min_count"]:
            print(f"      below min     : {r['below_min_count']:,}  ({r['below_min_pct']:.2f}%)")
        if r["above_max_count"]:
            print(f"      above max     : {r['above_max_count']:,}  ({r['above_max_pct']:.2f}%)")
        if r["iqr_outlier_count"]:
            print(f"      IQR outliers  : {r['iqr_outlier_count']:,}  ({r['iqr_outlier_pct']:.2f}%)  [advisory]")
