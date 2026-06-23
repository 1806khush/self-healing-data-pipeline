"""
src/agents/diagnoser.py

Rule-based Diagnoser agent — the first reasoning layer in the self-healing pipeline.

Responsibilities:
  1. Consume the Monitor report produced by src/detection/monitor.py
  2. Map every detected issue to a root cause and a concrete fix strategy
  3. Attach fix parameters so the Fixer can execute deterministically
  4. Assign a confidence score and flag low-confidence fixes for human approval
  5. Return an ordered action plan (schema fixes first, then null/type, then outliers)

Design:
  This version is purely rule-based — no LLM calls.  The same interface is
  preserved for the LLM-powered Diagnoser in Week 3, which will drop in as a
  direct replacement.

  "LLM suggests, deterministic code executes."  The Diagnoser only recommends;
  the Fixer decides whether to apply each fix.

Output schema (returned by diagnose()):
{
    "batch_id":     str,
    "timestamp":    str (ISO 8601),
    "total_issues": int,
    "diagnoses": [
        {
            "issue_index":        int,
            "detector":           str,
            "column":             str,
            "issue_type":         str,
            "severity":           str,
            "root_cause":         str,
            "fix_strategy":       str,
            "fix_params":         dict,
            "confidence":          float,   # 0.0 – 1.0 (dynamic, from confidence_scorer)
            "confidence_breakdown": dict,  # factor decomposition from scorer
            "confidence_reasoning": str,   # human-readable score explanation
            "requires_approval":  bool,    # True if confidence < APPROVAL_THRESHOLD
            "notes":              str
        }
    ],
    "action_plan": [
        # Same structure as diagnoses, ordered for safe sequential execution:
        #   1. schema fixes (renames)
        #   2. encoding / null fixes
        #   3. type fixes
        #   4. range / outlier fixes
        #   5. advisory (no action)
        # Within each group, higher severity first.
    ],
    "summary": {
        "total_diagnoses":    int,
        "auto_apply":         int,   # confidence >= APPROVAL_THRESHOLD
        "requires_approval":  int,
        "no_fix_available":   int,   # halt_pipeline / log_advisory
        "by_strategy":        {strategy_name: count}
    }
}
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from src.agents import confidence_scorer

# ─────────────────────────────────────────────
# Thresholds
# ─────────────────────────────────────────────

# Fixes with confidence below this value require human approval before execution.
APPROVAL_THRESHOLD: float = 0.85


# ─────────────────────────────────────────────
# Fix-strategy registry
# ─────────────────────────────────────────────

# Ordered list of fix groups for the action plan.
# Lower index = applied first.
_FIX_ORDER: dict[str, int] = {
    "rename_column":               0,   # schema — must run before column-level fixes
    "log_and_passthrough":         1,   # extra columns — harmless, log only
    "halt_pipeline":               2,   # missing column — escalate immediately
    "replace_encoded_nulls":       3,   # encoding: strings → NaN
    "impute_median":               4,   # null fill
    "impute_mode":                 5,   # null fill (categorical)
    "drop_rows":                   6,   # null drop (high-rate or datetime)
    "strip_currency_symbols":      7,   # type: "$12.50" → 12.50
    "strip_units_suffix":          8,   # type: "3 miles" → 3
    "coerce_to_numeric":           9,   # type: generic coerce
    "clamp_to_min":               10,   # outlier: enforce lower bound
    "clamp_to_max":               11,   # outlier: enforce upper bound
    "clamp_both":                 12,   # outlier: enforce both bounds
    "log_advisory":               13,   # statistical outlier — no action
}

_SEVERITY_ORDER: dict[str, int] = {
    "critical": 0, "high": 1, "medium": 2, "low": 3
}


# ─────────────────────────────────────────────
# Internal helpers
# ─────────────────────────────────────────────

def _issue_key(issue: dict) -> tuple:
    """Sort key: fix group order first, then severity."""
    strategy = issue.get("fix_strategy", "log_advisory")
    return (
        _FIX_ORDER.get(strategy, 99),
        _SEVERITY_ORDER.get(issue.get("severity", "low"), 3),
    )


def _requires_approval(confidence: float) -> bool:
    return confidence < APPROVAL_THRESHOLD


def _dtype_category(profile: dict, column: str) -> str:
    """Return 'numeric', 'datetime', or 'categorical' for a column."""
    dtypes = profile.get("schema", {}).get("expected_dtypes", {})
    dtype = dtypes.get(column, "object").lower()
    if "datetime" in dtype:
        return "datetime"
    if any(t in dtype for t in ("int", "float", "uint")):
        return "numeric"
    return "categorical"


# ─────────────────────────────────────────────
# Per-issue-type diagnosis rules
# ─────────────────────────────────────────────

def _diagnose_null_rate_exceeded(
    issue: dict,
    monitor_report: dict,
    profile: dict,
) -> dict:
    """
    Null rate exceeded.

    Cross-detector context: if type_error_detection also flagged this column
    with dominant_pattern='na_string', the true root cause is upstream encoding —
    the values arrived as strings like "N/A" that pandas converted to NaN on read.
    """
    col      = issue["column"]
    pct      = issue["pct_affected"]
    dtype_cat = _dtype_category(profile, col)

    # ── Cross-detector: check if type_detector also fired on this column ──
    type_report   = monitor_report["detectors"].get("type_error_detection", {})
    col_type_info = type_report.get("columns", {}).get(col, {})
    dominant_pat  = col_type_info.get("dominant_pattern", "")

    if dominant_pat == "na_string":
        # Encoding error — type_detector will handle the actual fix
        return {
            "root_cause":        "encoded_null_masquerading_as_nan",
            "fix_strategy":      "replace_encoded_nulls",
            "fix_params":        {"column": col, "then_cast_to": "float64"},
            "confidence":        0.90,
            "notes": (
                f"Column '{col}' has null_rate={pct:.1f}% because na-strings "
                f"(e.g. 'N/A', '--') were converted to NaN on CSV read.  "
                f"Fix: replace_encoded_nulls first, then type_detector will re-check."
            ),
        }

    # ── Datetime columns: can't impute — drop rows ──
    if dtype_cat == "datetime":
        return {
            "root_cause":   "timestamp_data_loss",
            "fix_strategy": "drop_rows",
            "fix_params":   {"column": col, "condition": "is_null"},
            "confidence":   0.75,
            "notes": (
                f"Datetime column '{col}' cannot be imputed safely.  "
                f"Dropping {pct:.1f}% of rows where value is null."
            ),
        }

    # ── Categorical: mode imputation ──
    if dtype_cat == "categorical":
        conf = 0.80 if pct <= 10 else 0.65
        return {
            "root_cause":   "missing_categorical_value",
            "fix_strategy": "impute_mode",
            "fix_params":   {"column": col, "strategy": "mode"},
            "confidence":   conf,
            "notes": (
                f"Categorical column '{col}' has {pct:.1f}% nulls.  "
                f"Mode imputation suggested."
            ),
        }

    # ── Numeric: impute for low rate, drop for high rate ──
    if pct <= 5.0:
        return {
            "root_cause":   "sporadic_data_loss",
            "fix_strategy": "impute_median",
            "fix_params":   {"column": col, "strategy": "median"},
            "confidence":   0.88,
            "notes": (
                f"Low null rate ({pct:.1f}%) in numeric column '{col}'.  "
                f"Median imputation is safe."
            ),
        }
    elif pct <= 20.0:
        return {
            "root_cause":   "partial_data_loss",
            "fix_strategy": "impute_median",
            "fix_params":   {"column": col, "strategy": "median"},
            "confidence":   0.72,
            "notes": (
                f"Moderate null rate ({pct:.1f}%) in numeric column '{col}'.  "
                f"Median imputation suggested but requires approval — "
                f"consider upstream investigation."
            ),
        }
    else:
        return {
            "root_cause":   "severe_data_loss",
            "fix_strategy": "drop_rows",
            "fix_params":   {"column": col, "condition": "is_null"},
            "confidence":   0.60,
            "notes": (
                f"High null rate ({pct:.1f}%) in numeric column '{col}'.  "
                f"Imputation would introduce too much synthetic data.  "
                f"Dropping null rows — requires approval."
            ),
        }


def _diagnose_encoded_nulls(issue: dict, profile: dict) -> dict:
    col = issue["column"]
    return {
        "root_cause":   "upstream_encoding_error",
        "fix_strategy": "replace_encoded_nulls",
        "fix_params":   {"column": col, "replace_with": float("nan")},
        "confidence":   0.95,
        "notes": (
            f"Column '{col}' contains string-encoded nulls (e.g. 'N/A', '--', 'missing').  "
            f"High confidence: replace with NaN, then re-run type check."
        ),
    }


def _diagnose_unparseable(
    issue: dict,
    monitor_report: dict,
    profile: dict,
) -> dict:
    col          = issue["column"]
    type_report  = monitor_report["detectors"].get("type_error_detection", {})
    col_info     = type_report.get("columns", {}).get(col, {})
    dominant_pat = col_info.get("dominant_pattern", "other")
    sample_bad   = col_info.get("sample_bad_values", [])

    if dominant_pat == "dollar":
        return {
            "root_cause":   "currency_formatting_error",
            "fix_strategy": "strip_currency_symbols",
            "fix_params":   {"column": col, "symbols": ["$", "£", "€", "¥"],
                             "sample_values": sample_bad[:3]},
            "confidence":   0.95,
            "notes": (
                f"Column '{col}' has currency-formatted values (e.g. '$12.50').  "
                f"Strip symbol and commas, cast to float."
            ),
        }

    if dominant_pat == "units":
        return {
            "root_cause":   "unit_suffix_in_numeric_field",
            "fix_strategy": "strip_units_suffix",
            "fix_params":   {"column": col, "sample_values": sample_bad[:3]},
            "confidence":   0.90,
            "notes": (
                f"Column '{col}' has unit-suffixed values (e.g. '3 miles', '2 pax').  "
                f"Extract numeric prefix."
            ),
        }

    if dominant_pat == "na_string":
        return {
            "root_cause":   "encoded_null_as_string",
            "fix_strategy": "replace_encoded_nulls",
            "fix_params":   {"column": col, "replace_with": float("nan"),
                             "sample_values": sample_bad[:3]},
            "confidence":   0.90,
            "notes": (
                f"Column '{col}' has na-string values (e.g. 'missing', '--') that "
                f"pandas did not auto-convert.  Replace with NaN."
            ),
        }

    # dominant_pat == "other"
    return {
        "root_cause":   "unknown_formatting_error",
        "fix_strategy": "coerce_to_numeric",
        "fix_params":   {"column": col, "errors": "coerce",
                         "sample_values": sample_bad[:3]},
        "confidence":   0.65,
        "notes": (
            f"Column '{col}' has unparseable values with no clear pattern.  "
            f"pd.to_numeric(errors='coerce') will NaN-out bad rows.  "
            f"Requires approval — investigate sample values."
        ),
    }


def _diagnose_below_minimum(issue: dict, monitor_report: dict, profile: dict) -> dict:
    col  = issue["column"]
    pct  = issue["pct_affected"]
    ranges = profile.get("value_ranges", {}).get("columns", {})
    lo   = ranges.get(col, {}).get("min", None)

    conf = 0.88 if pct <= 5.0 else 0.65
    return {
        "root_cause":   "value_below_business_minimum",
        "fix_strategy": "clamp_to_min",
        "fix_params":   {"column": col, "min_value": lo},
        "confidence":   conf,
        "notes": (
            f"{pct:.1f}% of '{col}' rows are below the minimum ({lo}).  "
            f"{'Clamping is safe at this rate.' if pct <= 5 else 'High rate — investigate upstream before clamping.'}"
        ),
    }


def _diagnose_above_maximum(issue: dict, monitor_report: dict, profile: dict) -> dict:
    col  = issue["column"]
    pct  = issue["pct_affected"]
    ranges = profile.get("value_ranges", {}).get("columns", {})
    hi   = ranges.get(col, {}).get("max", None)

    conf = 0.88 if pct <= 5.0 else 0.65
    return {
        "root_cause":   "value_above_business_maximum",
        "fix_strategy": "clamp_to_max",
        "fix_params":   {"column": col, "max_value": hi},
        "confidence":   conf,
        "notes": (
            f"{pct:.1f}% of '{col}' rows exceed the maximum ({hi}).  "
            f"{'Clamping is safe at this rate.' if pct <= 5 else 'High rate — investigate upstream before clamping.'}"
        ),
    }


def _diagnose_statistical_outlier(issue: dict, profile: dict) -> dict:
    col = issue["column"]
    return {
        "root_cause":   "natural_distribution_tail",
        "fix_strategy": "log_advisory",
        "fix_params":   {"column": col},
        "confidence":   0.99,
        "notes": (
            f"Column '{col}' has IQR-based statistical outliers — these are "
            f"within business-rule bounds.  No action taken; logged for audit trail."
        ),
    }


def _diagnose_missing_column(issue: dict, profile: dict) -> dict:
    col = issue["column"]
    return {
        "root_cause":   "column_absent_from_batch",
        "fix_strategy": "halt_pipeline",
        "fix_params":   {
            "column": col,
            "reason": (
                f"Expected column '{col}' is absent and has no probable rename match.  "
                f"Downstream transforms that reference this column will fail."
            ),
        },
        "confidence":   0.20,
        "notes": (
            f"Critical: '{col}' is missing with no rename candidate above confidence "
            f"threshold.  Pipeline halted — human review required."
        ),
    }


def _diagnose_probable_rename(issue: dict, monitor_report: dict) -> dict:
    col = issue["column"]
    schema_report  = monitor_report["detectors"].get("schema_detection", {})
    renames        = schema_report.get("probable_renames", [])
    match = next(
        (r for r in renames if r["expected_col"] == col), None
    )

    if match is None:
        # Shouldn't happen — fallback
        return _diagnose_missing_column(issue, {})

    to_col = match["actual_col"]
    conf   = float(match["confidence"])

    # Require approval if rename confidence is not very high
    return {
        "root_cause":   "column_renamed_upstream",
        "fix_strategy": "rename_column",
        "fix_params":   {"from_col": to_col, "to_col": col},
        "confidence":   conf,
        "notes": (
            f"Column '{col}' is absent but '{to_col}' is present with "
            f"{conf:.0%} rename confidence.  "
            f"{'Auto-apply rename.' if conf >= APPROVAL_THRESHOLD else 'Requires approval — verify rename before applying.'}"
        ),
    }


def _diagnose_extra_column(issue: dict) -> dict:
    col = issue["column"]
    return {
        "root_cause":   "new_column_added_upstream",
        "fix_strategy": "log_and_passthrough",
        "fix_params":   {"column": col},
        "confidence":   0.95,
        "notes": (
            f"Unexpected column '{col}' present in batch.  "
            f"Not a failure — logged for schema audit.  No transformation applied."
        ),
    }


# ─────────────────────────────────────────────
# Main entry point
# ─────────────────────────────────────────────

def diagnose(
    monitor_report: dict,
    profile: dict,
) -> dict:
    """
    Produce a structured diagnosis for every issue in a Monitor report.

    Args:
        monitor_report: Output of monitor.run() — contains 'all_issues' flat list
                        plus the per-detector sub-reports for context lookups.
        profile:        Baseline profile dict (config/baseline_profile.json)

    Returns:
        Diagnosis report (see module docstring for full schema).
    """
    batch_id  = monitor_report.get("batch_id", "unknown")
    timestamp = datetime.now(timezone.utc).isoformat()
    all_issues: list[dict] = monitor_report.get("all_issues", [])

    diagnoses: list[dict] = []

    for idx, issue in enumerate(all_issues):
        issue_type = issue["issue_type"]
        detector   = issue["detector"]

        # ── Dispatch to per-type rule ──
        rule_result: dict[str, Any]

        if issue_type == "null_rate_exceeded":
            rule_result = _diagnose_null_rate_exceeded(issue, monitor_report, profile)

        elif issue_type == "encoded_nulls_found":
            rule_result = _diagnose_encoded_nulls(issue, profile)

        elif issue_type == "unparseable_values":
            rule_result = _diagnose_unparseable(issue, monitor_report, profile)

        elif issue_type == "below_minimum":
            rule_result = _diagnose_below_minimum(issue, monitor_report, profile)

        elif issue_type == "above_maximum":
            rule_result = _diagnose_above_maximum(issue, monitor_report, profile)

        elif issue_type == "statistical_outlier":
            rule_result = _diagnose_statistical_outlier(issue, profile)

        elif issue_type == "missing_column":
            rule_result = _diagnose_missing_column(issue, profile)

        elif issue_type == "probable_rename":
            rule_result = _diagnose_probable_rename(issue, monitor_report)

        elif issue_type == "extra_column":
            rule_result = _diagnose_extra_column(issue)

        else:
            rule_result = {
                "root_cause":   "unknown_issue_type",
                "fix_strategy": "log_advisory",
                "fix_params":   {"column": issue.get("column"), "issue_type": issue_type},
                "confidence":   0.50,
                "notes":        f"Unrecognised issue type '{issue_type}' — logged for review.",
            }

        # ── Dynamic confidence scoring (Day 10) ──
        # Score is computed from 4 factors: fix reversibility (base), severity,
        # affected-row percentage, and detector reliability.
        # The rule function's "confidence" hint is ignored — the scorer owns it.
        scored = confidence_scorer.score(
            fix_strategy  = rule_result["fix_strategy"],
            severity      = issue["severity"],
            pct_affected  = issue.get("pct_affected", 0.0),
            detector      = detector,
        )

        diagnoses.append({
            "issue_index":          idx,
            "detector":             detector,
            "column":               issue["column"],
            "issue_type":           issue_type,
            "severity":             issue["severity"],
            "pct_affected":         issue.get("pct_affected", 0.0),
            "root_cause":           rule_result["root_cause"],
            "fix_strategy":         rule_result["fix_strategy"],
            "fix_params":           rule_result["fix_params"],
            "confidence":           scored["score"],
            "confidence_breakdown": scored["breakdown"],
            "confidence_reasoning": scored["reasoning"],
            "requires_approval":    scored["requires_approval"],
            "notes":                rule_result["notes"],
        })

    # ── Build ordered action plan ──
    # Exclude log_advisory from the executable plan but keep everything else.
    # Within each fix-order bucket, sort by severity (critical first).
    action_plan = sorted(
        [d for d in diagnoses],
        key=_issue_key,
    )

    # ── Summary ──
    auto_apply         = sum(1 for d in diagnoses if not d["requires_approval"]
                             and d["fix_strategy"] != "log_advisory"
                             and d["fix_strategy"] != "halt_pipeline")
    requires_approval  = sum(1 for d in diagnoses if d["requires_approval"]
                             and d["fix_strategy"] not in ("log_advisory", "halt_pipeline"))
    no_fix             = sum(1 for d in diagnoses
                             if d["fix_strategy"] in ("log_advisory", "halt_pipeline"))

    strategy_counts: dict[str, int] = {}
    for d in diagnoses:
        s = d["fix_strategy"]
        strategy_counts[s] = strategy_counts.get(s, 0) + 1

    return {
        "batch_id":     batch_id,
        "timestamp":    timestamp,
        "total_issues": len(all_issues),
        "diagnoses":    diagnoses,
        "action_plan":  action_plan,
        "summary": {
            "total_diagnoses":   len(diagnoses),
            "auto_apply":        auto_apply,
            "requires_approval": requires_approval,
            "no_fix_available":  no_fix,
            "by_strategy":       strategy_counts,
        },
    }


# ─────────────────────────────────────────────
# Pretty printer
# ─────────────────────────────────────────────

def print_report(report: dict) -> None:
    """Print a human-readable diagnosis report."""
    s = report["summary"]
    print(f"\n{'='*70}")
    print(f"  Diagnosis Report — {report['batch_id']}")
    print(f"  Issues analysed  : {report['total_issues']}")
    print(f"  Auto-apply       : {s['auto_apply']}")
    print(f"  Requires approval: {s['requires_approval']}")
    print(f"  No fix / advisory: {s['no_fix_available']}")
    print(f"{'='*70}")

    sev_icon = {"critical": "🔴", "high": "🟠", "medium": "🟡", "low": "🔵"}
    approval_icon = {True: "🔒", False: "✅"}

    for d in report["action_plan"]:
        sev  = sev_icon.get(d["severity"], "•")
        appr = approval_icon[d["requires_approval"]]
        print(f"\n  {sev} {appr} [{d['severity'].upper():8}] {d['column']}")
        print(f"      issue      : {d['issue_type']}")
        print(f"      root_cause : {d['root_cause']}")
        print(f"      fix        : {d['fix_strategy']}  (confidence={d['confidence']:.2f})")
        if d.get("confidence_reasoning"):
            print(f"      scoring    : {d['confidence_reasoning'][:110]}")
        if d["requires_approval"]:
            print(f"      ⚠️  APPROVAL REQUIRED")
        print(f"      notes      : {d['notes'][:120]}")
