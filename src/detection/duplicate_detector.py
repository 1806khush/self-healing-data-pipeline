"""
src/detection/duplicate_detector.py

Duplicate Row Detector — detects exact and key-field duplicate rows.

Two modes:
  1. Exact duplicates  — all columns identical
  2. Key-field duplicates — subset of business-key columns identical
     (trip identity keys are typically: tpep_pickup_datetime, PULocationID,
      DOLocationID, passenger_count — configurable via profile)

The detector flags duplicates by percentage of the batch affected.

Output schema (mirrors other detectors):
{
    "detector":    "duplicate_detection",
    "batch_id":    str,
    "timestamp":   str (ISO 8601),
    "total_rows":  int,
    "passed":      bool,
    "issues": [
        {
            "column":        str,   # "__all_columns__" | "key_fields"
            "issue_type":    str,   # "exact_duplicates" | "key_duplicates"
            "severity":      str,   # low/medium/high/critical
            "expected":      str,   # "0 duplicate rows"
            "actual":        str,   # "N duplicate rows (X.XX%)"
            "rows_affected": int,
            "pct_affected":  float,
        }
    ],
    "stats": {
        "exact_duplicate_rows": int,
        "exact_duplicate_pct":  float,
        "key_duplicate_rows":   int,       # 0 if no key_fields configured
        "key_duplicate_pct":    float,
        "key_fields_used":      list[str],
    }
}
"""

from __future__ import annotations

from datetime import datetime, timezone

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
# Thresholds
# ─────────────────────────────────────────────

# Any duplicate rate above this triggers an issue (allow a tiny fuzz margin)
_EXACT_THRESHOLD_PCT  = 0.0   # any duplicates are flagged
_KEY_THRESHOLD_PCT    = 0.0   # any key duplicates are flagged

# Profile key for overriding the business key fields
_PROFILE_KEY          = "duplicate_key_fields"

# Default key fields for NYC Yellow Taxi data (if not overridden in profile)
_DEFAULT_KEY_FIELDS: list[str] = [
    "tpep_pickup_datetime",
    "tpep_dropoff_datetime",
    "PULocationID",
    "DOLocationID",
    "passenger_count",
]


# ─────────────────────────────────────────────
# Core detector
# ─────────────────────────────────────────────

def detect(
    df: pd.DataFrame,
    profile: dict,
    batch_id: str | None = None,
) -> dict:
    """
    Detect exact and key-field duplicate rows.

    Args:
        df:       DataFrame batch to inspect
        profile:  Baseline profile dict — may contain 'duplicate_key_fields'
        batch_id: Optional batch identifier

    Returns:
        Duplicate detection report (see module docstring for schema)
    """
    batch_id  = batch_id or f"batch_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"
    timestamp = datetime.now(timezone.utc).isoformat()
    n         = len(df)
    issues: list[dict] = []

    # ── 1. Exact duplicates ──
    if n == 0:
        exact_dup_rows = 0
        exact_dup_pct  = 0.0
    else:
        exact_dup_rows = int(df.duplicated(keep="first").sum())
        exact_dup_pct  = round(exact_dup_rows / n * 100, 4)

    if exact_dup_rows > 0:
        sev = _severity(exact_dup_pct)
        issues.append({
            "column":        "__all_columns__",
            "issue_type":    "exact_duplicates",
            "severity":      sev,
            "expected":      "0 duplicate rows",
            "actual":        f"{exact_dup_rows} duplicate rows ({exact_dup_pct:.2f}%)",
            "rows_affected": exact_dup_rows,
            "pct_affected":  exact_dup_pct,
        })

    # ── 2. Key-field duplicates ──
    key_fields: list[str] = profile.get(_PROFILE_KEY, _DEFAULT_KEY_FIELDS)
    # Only use key fields that are actually present in the DataFrame
    available_keys = [k for k in key_fields if k in df.columns]

    key_dup_rows = 0
    key_dup_pct  = 0.0

    if available_keys and n > 0:
        key_dup_rows = int(df.duplicated(subset=available_keys, keep="first").sum())
        key_dup_pct  = round(key_dup_rows / n * 100, 4)

        # Only report key dups if they exceed exact dups (avoids double-counting)
        if key_dup_rows > exact_dup_rows:
            sev = _severity(key_dup_pct)
            issues.append({
                "column":        "key_fields",
                "issue_type":    "key_duplicates",
                "severity":      sev,
                "expected":      "0 key-field duplicate rows",
                "actual":        (
                    f"{key_dup_rows} rows share identical key fields "
                    f"({key_dup_pct:.2f}%)"
                ),
                "rows_affected": key_dup_rows,
                "pct_affected":  key_dup_pct,
            })

    passed = len(issues) == 0

    return {
        "detector":   "duplicate_detection",
        "batch_id":   batch_id,
        "timestamp":  timestamp,
        "total_rows": n,
        "passed":     passed,
        "issues":     issues,
        "stats": {
            "exact_duplicate_rows": exact_dup_rows,
            "exact_duplicate_pct":  exact_dup_pct,
            "key_duplicate_rows":   key_dup_rows,
            "key_duplicate_pct":    key_dup_pct,
            "key_fields_used":      available_keys,
        },
    }


# ─────────────────────────────────────────────
# Pretty printer
# ─────────────────────────────────────────────

def print_report(report: dict) -> None:
    """Print a compact duplicate detection summary."""
    status = "✅ CLEAN" if report["passed"] else "❌ DUPLICATES FOUND"
    s = report["stats"]

    print(f"\n  Duplicate Detection — {report['batch_id']}")
    print(f"  Status        : {status}")
    print(f"  Rows checked  : {report['total_rows']:,}")
    print(f"  Exact dups    : {s['exact_duplicate_rows']} ({s['exact_duplicate_pct']:.2f}%)")
    if s["key_fields_used"]:
        print(f"  Key-field dups: {s['key_duplicate_rows']} ({s['key_duplicate_pct']:.2f}%)")
        print(f"  Key fields    : {', '.join(s['key_fields_used'])}")
    for issue in report["issues"]:
        print(f"  ⚠️  [{issue['severity'].upper()}] {issue['issue_type']}: {issue['actual']}")
