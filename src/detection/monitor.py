"""
src/detection/monitor.py

Monitor — the single entry point the Monitor agent calls.

Runs all 5 detectors in sequence and returns a unified report:

  1. schema_detector     — structural integrity (columns present and named correctly)
  2. null_detector       — missing / encoded null values
  3. type_detector       — unparseable / wrong-dtype values
  4. outlier_detector    — out-of-range and statistical outliers
  5. duplicate_detector  — exact and key-field duplicate rows

Design principles:
  • Detectors run independently — a schema failure does not skip the others.
  • All `issues` lists are merged into a single flat `all_issues` list.
  • `overall_passed` is True only if all 4 detectors passed.
  • The report is self-contained — an agent can act on it without re-running any check.

Output schema:
{
    "batch_id":       str,
    "timestamp":      str (ISO 8601),
    "total_rows":     int,
    "overall_passed": bool,
    "detectors": {
        "schema_detection":      { ... },  # full schema_detector report
        "null_detection":        { ... },  # full null_detector report
        "type_error_detection":  { ... },  # full type_detector report
        "outlier_detection":     { ... },  # full outlier_detector report
        "duplicate_detection":   { ... },  # full duplicate_detector report
    },
    "all_issues": [                        # flat list — all issues from all detectors
        {
            "detector":      str,          # which detector raised this
            "column":        str,
            "issue_type":    str,
            "severity":      str,
            "expected":      str,
            "actual":        str,
            "rows_affected": int,
            "pct_affected":  float
        }
    ],
    "issue_summary": {
        "total":    int,
        "critical": int,
        "high":     int,
        "medium":   int,
        "low":      int,
        "by_detector": {
            "schema_detection":    int,
            "null_detection":      int,
            "type_error_detection": int,
            "outlier_detection":   int,
            "duplicate_detection": int,
        }
    }
}
"""

from __future__ import annotations

from datetime import datetime, timezone

import pandas as pd

from src.detection import null_detector, type_detector, outlier_detector, schema_detector, duplicate_detector


# ─────────────────────────────────────────────
# Monitor — main entry point
# ─────────────────────────────────────────────

def run(
    df: pd.DataFrame,
    profile: dict,
    batch_id: str | None = None,
) -> dict:
    """
    Run all 4 detectors and return a unified monitoring report.

    Args:
        df:       Batch DataFrame to inspect
        profile:  Baseline profile dict (config/baseline_profile.json)
        batch_id: Optional identifier for this batch

    Returns:
        Unified monitoring report (see module docstring for full schema)
    """
    batch_id  = batch_id or f"batch_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"
    timestamp = datetime.now(timezone.utc).isoformat()

    # ── Run all detectors ──
    schema_report    = schema_detector.detect(df, profile, batch_id=batch_id)
    null_report      = null_detector.detect(df, profile, batch_id=batch_id)
    type_report      = type_detector.detect(df, profile, batch_id=batch_id)
    outlier_report   = outlier_detector.detect(df, profile, batch_id=batch_id)
    dup_report       = duplicate_detector.detect(df, profile, batch_id=batch_id)

    detector_reports = {
        "schema_detection":    schema_report,
        "null_detection":      null_report,
        "type_error_detection": type_report,
        "outlier_detection":   outlier_report,
        "duplicate_detection": dup_report,
    }

    # ── Merge issues into flat list ──
    all_issues: list[dict] = []
    for detector_name, report in detector_reports.items():
        for issue in report["issues"]:
            all_issues.append({"detector": detector_name, **issue})

    # ── Summary ──
    sev_counts = {s: 0 for s in ("critical", "high", "medium", "low")}
    for issue in all_issues:
        sev_counts[issue["severity"]] += 1

    by_detector = {
        name: sum(1 for i in all_issues if i["detector"] == name)
        for name in detector_reports
    }

    overall_passed = all(r["passed"] for r in detector_reports.values())

    return {
        "batch_id":       batch_id,
        "timestamp":      timestamp,
        "total_rows":     len(df),
        "overall_passed": overall_passed,
        "detectors":      detector_reports,
        "all_issues":     all_issues,
        "issue_summary": {
            "total":       len(all_issues),
            **sev_counts,
            "by_detector": by_detector,
        },
    }


# ─────────────────────────────────────────────
# Pretty printer
# ─────────────────────────────────────────────

def print_report(report: dict) -> None:
    """Print a compact summary of a Monitor report."""
    status = "✅ ALL CLEAR" if report["overall_passed"] else "❌ ISSUES FOUND"
    s = report["issue_summary"]

    print(f"\n{'='*65}")
    print(f"  Monitor Report — {report['batch_id']}")
    print(f"  Rows      : {report['total_rows']:,}")
    print(f"  Status    : {status}")
    print(f"  Issues    : {s['total']}  "
          f"[critical={s['critical']}  high={s['high']}  "
          f"medium={s['medium']}  low={s['low']}]")
    print(f"{'='*65}")

    print(f"\n  {'Detector':<25}  {'Pass?':<8}  Issues")
    print(f"  {'-'*50}")
    for name, det_report in report["detectors"].items():
        icon   = "✓" if det_report["passed"] else "✗"
        count  = s["by_detector"][name]
        print(f"  {icon} {name:<23}  {str(det_report['passed']):<8}  {count}")

    if report["all_issues"]:
        print(f"\n  Top issues:")
        sev_order = {"critical": 0, "high": 1, "medium": 2, "low": 3}
        sorted_issues = sorted(
            report["all_issues"],
            key=lambda i: sev_order.get(i["severity"], 4)
        )
        sev_icon = {"critical": "🔴", "high": "🟠", "medium": "🟡", "low": "🔵"}
        for issue in sorted_issues[:10]:
            icon = sev_icon.get(issue["severity"], "•")
            print(f"    {icon} [{issue['severity'].upper():8}] "
                  f"{issue['column']:<22} {issue['issue_type']}")
