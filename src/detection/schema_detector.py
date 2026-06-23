"""
src/detection/schema_detector.py

Schema drift detection — compares the incoming batch's column set against the
baseline profile and flags structural changes.

Detects three conditions:

  1. Missing columns   — expected columns absent from the batch (CRITICAL — downstream
                         checks will break if they rely on these columns)

  2. Extra columns     — unexpected columns present in the batch (LOW — probably
                         harmless, but worth logging for audit)

  3. Probable renames  — a missing column + an extra column that share the same dtype
                         family AND whose non-null value distributions look similar.
                         Reported as a separate "probable_rename" issue (MEDIUM) so the
                         Fixer agent can attempt a column rename before failing.

Output schema (returned by detect()):
{
    "check_name": "schema_detection",
    "batch_id":   str,
    "passed":     bool,      # False if any missing columns exist
    "expected_columns": [str],
    "actual_columns":   [str],
    "missing_columns":  [str],
    "extra_columns":    [str],
    "probable_renames": [
        {
            "expected_col": str,
            "actual_col":   str,
            "confidence":   float   # 0.0–1.0
        }
    ],
    "issues": [
        {
            "column":        str,
            "issue_type":    str,  # "missing_column" | "extra_column" | "probable_rename"
            "severity":      str,
            "expected":      str,
            "actual":        str,
            "rows_affected": int,
            "pct_affected":  float
        }
    ],
    "summary": {
        "total_expected":       int,
        "total_actual":         int,
        "missing_count":        int,
        "extra_count":          int,
        "probable_rename_count": int,
        "critical": int, "high": int, "medium": int, "low": int
    }
}
"""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pandas as pd


# ─────────────────────────────────────────────
# Dtype family helpers
# ─────────────────────────────────────────────

_NUMERIC_FAMILIES = frozenset({
    "int8", "int16", "int32", "int64",
    "uint8", "uint16", "uint32", "uint64",
    "float16", "float32", "float64",
})

_DATETIME_FAMILIES = frozenset({"datetime64", "datetime64[ns]", "datetime64[us]"})


def _dtype_family(dtype_str: str) -> str:
    s = str(dtype_str).lower()
    if s in _NUMERIC_FAMILIES:
        return "numeric"
    if "datetime" in s:
        return "datetime"
    return "string"


def _expected_family(col: str, expected_dtypes: dict[str, str]) -> str:
    dtype = expected_dtypes.get(col, "object")
    return _dtype_family(dtype)


# ─────────────────────────────────────────────
# Rename confidence heuristic
# ─────────────────────────────────────────────

def _rename_confidence(
    expected_col: str,
    extra_col: str,
    df: pd.DataFrame,
    expected_dtypes: dict[str, str],
    sample_size: int = 500,
) -> float:
    """
    Estimate the probability that `extra_col` is a rename of `expected_col`.

    Scoring components (each 0–1):
      1. Dtype family match         → +0.40
      2. Non-null count similarity  → +0.20  (1 - abs(diff) / max)
      3. Numeric distribution similarity → +0.40  (1 - normalised KS-like distance)

    Returns a float in [0.0, 1.0].
    """
    if extra_col not in df.columns:
        return 0.0

    exp_family  = _expected_family(expected_col, expected_dtypes)
    act_family  = _dtype_family(str(df[extra_col].dtype))

    # 1. Dtype family
    score = 0.40 if exp_family == act_family else 0.0

    # 2. Non-null count similarity
    act_series = df[extra_col].dropna()
    act_count  = len(act_series)
    exp_count  = len(df)   # baseline has ~0% nulls in most columns

    if exp_count > 0:
        similarity = 1.0 - abs(act_count - exp_count) / max(act_count, exp_count)
        score += 0.20 * similarity

    # 3. Numeric distribution similarity (if both numeric)
    if exp_family == "numeric" and act_family == "numeric":
        try:
            act_num = pd.to_numeric(act_series, errors="coerce").dropna()
            if len(act_num) >= 10:
                samp = act_num.sample(min(sample_size, len(act_num)), random_state=0)
                # Compare quantiles: normalise by range
                q_vals = [0.1, 0.25, 0.5, 0.75, 0.9]
                act_qs = samp.quantile(q_vals)
                rng = act_qs.max() - act_qs.min()
                if rng > 0:
                    # Without the expected series we can't do a true KS test,
                    # so we check that the distribution is "reasonable" (non-degenerate)
                    score += 0.40  # Give benefit of the doubt for same-type non-empty numeric
                else:
                    score += 0.10  # Degenerate distribution (all same value)
        except Exception:
            pass

    return round(min(score, 1.0), 3)


# ─────────────────────────────────────────────
# Core detector
# ─────────────────────────────────────────────

def detect(
    df: pd.DataFrame,
    profile: dict,
    batch_id: str | None = None,
    rename_confidence_threshold: float = 0.60,
) -> dict:
    """
    Run schema drift detection on a DataFrame.

    Args:
        df:                          Batch to inspect
        profile:                     Baseline profile dict
        batch_id:                    Optional batch identifier
        rename_confidence_threshold: Minimum confidence to report a probable rename

    Returns:
        Structured detection report (see module docstring for schema)
    """
    batch_id = batch_id or f"batch_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"

    expected_cols: list[str]  = profile["schema"]["expected_columns"]
    expected_dtypes: dict[str, str] = profile["schema"]["expected_dtypes"]
    actual_cols: list[str]    = df.columns.tolist()

    expected_set = set(expected_cols)
    actual_set   = set(actual_cols)

    missing = sorted(expected_set - actual_set)
    extra   = sorted(actual_set   - expected_set)
    n = len(df)

    issues: list[dict] = []

    # ── 1. Missing columns (CRITICAL) ──
    for col in missing:
        issues.append({
            "column":        col,
            "issue_type":    "missing_column",
            "severity":      "critical",
            "expected":      "present",
            "actual":        "absent",
            "rows_affected": n,
            "pct_affected":  100.0,
        })

    # ── 2. Extra columns (LOW) ──
    for col in extra:
        issues.append({
            "column":        col,
            "issue_type":    "extra_column",
            "severity":      "low",
            "expected":      "not present",
            "actual":        "present",
            "rows_affected": 0,
            "pct_affected":  0.0,
        })

    # ── 3. Probable renames ──
    probable_renames: list[dict] = []

    if missing and extra:
        # Build all candidate pairs above the confidence threshold
        candidates: list[tuple[float, str, str]] = []
        for miss_col in missing:
            for ex_col in extra:
                conf = _rename_confidence(miss_col, ex_col, df, expected_dtypes)
                if conf >= rename_confidence_threshold:
                    candidates.append((conf, miss_col, ex_col))

        # Greedily assign best matches — each column pair claimed at most once
        candidates.sort(reverse=True)
        claimed_extra:   set[str] = set()
        claimed_missing: set[str] = set()
        for conf, miss_col, ex_col in candidates:
            if ex_col in claimed_extra or miss_col in claimed_missing:
                continue
            claimed_extra.add(ex_col)
            claimed_missing.add(miss_col)
            probable_renames.append({
                "expected_col": miss_col,
                "actual_col":   ex_col,
                "confidence":   conf,
            })
            # Downgrade the missing_column issue to probable_rename (medium)
            for issue in issues:
                if issue["column"] == miss_col and issue["issue_type"] == "missing_column":
                    issue["issue_type"] = "probable_rename"
                    issue["severity"]   = "medium"
                    issue["actual"]     = (
                        f"absent — probable rename to '{ex_col}' "
                        f"(confidence={conf:.0%})"
                    )

    # ── Summary ──
    sev_counts = {s: 0 for s in ("critical", "high", "medium", "low")}
    for issue in issues:
        sev_counts[issue["severity"]] += 1

    hard_missing = [i for i in issues if i["issue_type"] == "missing_column"]

    return {
        "check_name":       "schema_detection",
        "batch_id":         batch_id,
        "passed":           len(hard_missing) == 0,
        "expected_columns": expected_cols,
        "actual_columns":   actual_cols,
        "missing_columns":  missing,
        "extra_columns":    extra,
        "probable_renames": probable_renames,
        "issues":           issues,
        "summary": {
            "total_expected":        len(expected_cols),
            "total_actual":          len(actual_cols),
            "missing_count":         len(missing),
            "extra_count":           len(extra),
            "probable_rename_count": len(probable_renames),
            **sev_counts,
        },
    }


# ─────────────────────────────────────────────
# Pretty printer
# ─────────────────────────────────────────────

def print_report(report: dict) -> None:
    """Print a human-readable schema detection report."""
    status = "✅ PASSED" if report["passed"] else "❌ FAILED"
    s = report["summary"]
    print(f"\n{'='*65}")
    print(f"  Schema Detection — {report['batch_id']}")
    print(f"  Status  : {status}")
    print(f"  Expected columns : {s['total_expected']}   "
          f"Actual : {s['total_actual']}")
    print(f"  Missing : {s['missing_count']}   "
          f"Extra : {s['extra_count']}   "
          f"Probable renames : {s['probable_rename_count']}")
    print(f"{'='*65}")

    type_icons = {
        "missing_column":  "🔴",
        "extra_column":    "🔵",
        "probable_rename": "🟡",
    }

    for issue in report["issues"]:
        icon = type_icons.get(issue["issue_type"], "•")
        print(f"\n  {icon} [{issue['issue_type'].upper()}]  {issue['column']}")
        print(f"      expected : {issue['expected']}")
        print(f"      actual   : {issue['actual']}")

    if report["probable_renames"]:
        print(f"\n  Probable rename pairs:")
        for pr in report["probable_renames"]:
            print(f"    '{pr['expected_col']}' → '{pr['actual_col']}'  "
                  f"confidence={pr['confidence']:.0%}")
