"""
src/evaluation/evaluator.py

Evaluation Framework — Day 12 deliverable.

Measures how well the pipeline detects and heals injected data problems.

Two measurement dimensions
──────────────────────────
1. Detection quality (precision / recall / F1)
   - Ground truth = BugInjector manifest (what was deliberately injected)
   - Predictions  = diagnoser diagnoses (what the pipeline found)
   - A detection is a True Positive if the right detector caught the right column
   - Undetected injections → False Negatives
   - Detections on non-injected columns → False Positives

2. Healing quality (per-column healing rate)
   - Compares the corrupted DataFrame (before) to the healed DataFrame (after)
   - For each injection: what fraction of corrupted rows were actually fixed?

Injection → detector mapping
─────────────────────────────
  nulls         → null_detection        (issue_type: null_rate_exceeded)
  type_errors   → type_error_detection  (issue_type: unparseable_values)
  outliers      → outlier_detection     (issue_types: below_minimum, above_maximum)
  schema_drift  → schema_detection      (issue_types: probable_rename, missing_column)
  duplicates    → duplicate_detection   (issue_types: exact_duplicates, key_duplicates)

Usage
─────
    from src.evaluation.evaluator import evaluate

    eval_report = evaluate(manifest, diagnosis_report, before_df, after_df)
    print_report(eval_report)
"""

from __future__ import annotations

import math
from typing import Any


# ─────────────────────────────────────────────
# Injection → Detector mapping
# ─────────────────────────────────────────────

_INJECTION_TO_DETECTOR: dict[str, str] = {
    "nulls":        "null_detection",
    "type_errors":  "type_error_detection",
    "outliers":     "outlier_detection",
    "schema_drift": "schema_detection",
    "duplicates":   "duplicate_detection",
}

# Issue types that count as "real" fixes (not advisory / halt)
_OUTLIER_ISSUE_TYPES = {"below_minimum", "above_maximum"}
_SCHEMA_INJECTED_ISSUE_TYPES = {"probable_rename", "missing_column"}


# ─────────────────────────────────────────────
# Step 1 — Build ground-truth injection units
# ─────────────────────────────────────────────

def _injection_units(manifest: dict) -> list[dict]:
    """
    Flatten the BugInjector manifest into a list of (injection_type, column) pairs.

    Each unit represents one detectable injection target.

    Returns list of dicts:
        {injection_type, column, detector, rows_injected}
    """
    units = []
    for inj in manifest.get("injections", []):
        inj_type = inj["injection_type"]
        detector  = _INJECTION_TO_DETECTOR.get(inj_type, "unknown")

        if inj_type == "nulls":
            for detail in inj.get("details", []):
                units.append({
                    "injection_type": inj_type,
                    "column":         detail["column"],
                    "detector":       detector,
                    "rows_injected":  detail.get("rows_injected", 0),
                })

        elif inj_type == "type_errors":
            for detail in inj.get("details", []):
                units.append({
                    "injection_type": inj_type,
                    "column":         detail["column"],
                    "detector":       detector,
                    "rows_injected":  detail.get("rows_injected", 0),
                })

        elif inj_type == "outliers":
            for detail in inj.get("details", []):
                units.append({
                    "injection_type": inj_type,
                    "column":         detail["column"],
                    "detector":       detector,
                    "rows_injected":  detail.get("rows_injected", 0),
                })

        elif inj_type == "schema_drift":
            details = inj.get("details", {})
            for old_col, new_col in details.get("renamed", {}).items():
                units.append({
                    "injection_type": inj_type,
                    "column":         old_col,   # the expected (original) column name
                    "detector":       detector,
                    "rows_injected":  manifest.get("source_rows", 0),
                })
            for col in details.get("dropped", []):
                units.append({
                    "injection_type": inj_type,
                    "column":         col,
                    "detector":       detector,
                    "rows_injected":  manifest.get("source_rows", 0),
                })

        elif inj_type == "duplicates":
            units.append({
                "injection_type": inj_type,
                "column":         "__all__",
                "detector":       detector,
                "rows_injected":  inj.get("total_rows_affected", 0),
            })

    return units


# ─────────────────────────────────────────────
# Step 2 — Match injections to detections
# ─────────────────────────────────────────────

def match_injections_to_detections(
    manifest:  dict,
    diagnoses: list[dict],
) -> list[dict]:
    """
    For each injection unit, determine whether it was detected.

    An injection is detected (TP) if the diagnosis list contains at least one
    entry from the expected detector for the same column.

    Also identifies False Positives: detections on columns / detectors that
    don't correspond to any injected unit.

    Returns list of match dicts:
        {injection_type, column, detector, rows_injected,
         detected: bool, matched_diagnoses: list[dict]}
    Plus appended FP records:
        {injection_type: None, column, detector, detected: True, is_fp: True}
    """
    units = _injection_units(manifest)

    # Index diagnoses by (detector, column)
    det_index: dict[tuple[str, str], list[dict]] = {}
    for d in diagnoses:
        key = (d.get("detector", ""), d.get("column", ""))
        det_index.setdefault(key, []).append(d)

    # For schema_drift renames: also match by issue_type since column may differ
    schema_diags = [
        d for d in diagnoses
        if d.get("detector") == "schema_detection"
        and d.get("issue_type") in _SCHEMA_INJECTED_ISSUE_TYPES
    ]

    matches = []
    matched_diag_ids: set[int] = set()

    for unit in units:
        expected_det = unit["detector"]
        col          = unit["column"]
        found: list[dict] = []

        if unit["injection_type"] == "schema_drift":
            # Match rename: look for probable_rename diagnosis involving original col
            for d in schema_diags:
                params = d.get("fix_params", {})
                if (d.get("issue_type") == "probable_rename" and
                        params.get("to_col") == col):
                    found.append(d)
                    matched_diag_ids.add(id(d))

        elif unit["injection_type"] == "duplicates":
            # Match any duplicate_detection issue
            found = [
                d for d in diagnoses
                if d.get("detector") == "duplicate_detection"
            ]
            for d in found:
                matched_diag_ids.add(id(d))

        else:
            # Direct column match
            key = (expected_det, col)
            found = det_index.get(key, [])
            for d in found:
                matched_diag_ids.add(id(d))

        matches.append({
            **unit,
            "detected":           len(found) > 0,
            "matched_diagnoses":  found,
        })

    # False Positives: detections not matched to any injection
    injected_detectors = {_INJECTION_TO_DETECTOR[inj["injection_type"]]
                          for inj in manifest.get("injections", [])
                          if inj["injection_type"] in _INJECTION_TO_DETECTOR}

    for d in diagnoses:
        if id(d) not in matched_diag_ids:
            det = d.get("detector", "")
            # Only count as FP if it came from a detector we were using for injections
            if det in injected_detectors:
                matches.append({
                    "injection_type": None,
                    "column":         d.get("column"),
                    "detector":       det,
                    "rows_injected":  0,
                    "detected":       True,
                    "matched_diagnoses": [d],
                    "is_fp":          True,
                })

    return matches


# ─────────────────────────────────────────────
# Step 3 — Precision / Recall / F1
# ─────────────────────────────────────────────

def precision_recall_f1(matches: list[dict]) -> dict:
    """
    Compute precision, recall, F1 overall and per detector.

    A match record is:
      TP if detected=True  and is_fp is not True
      FN if detected=False
      FP if is_fp=True

    Returns:
        {
          "overall": {tp, fp, fn, precision, recall, f1},
          "by_detector": {
              detector_name: {tp, fp, fn, precision, recall, f1}
          }
        }
    """
    def _metrics(tp: int, fp: int, fn: int) -> dict:
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1        = (2 * precision * recall / (precision + recall)
                     if (precision + recall) > 0 else 0.0)
        return {
            "tp": tp, "fp": fp, "fn": fn,
            "precision": round(precision, 4),
            "recall":    round(recall, 4),
            "f1":        round(f1, 4),
        }

    overall_tp = overall_fp = overall_fn = 0
    by_det: dict[str, dict[str, int]] = {}

    for m in matches:
        det = m.get("detector", "unknown")
        by_det.setdefault(det, {"tp": 0, "fp": 0, "fn": 0})

        if m.get("is_fp"):
            overall_fp          += 1
            by_det[det]["fp"]   += 1
        elif m["detected"]:
            overall_tp          += 1
            by_det[det]["tp"]   += 1
        else:
            overall_fn          += 1
            by_det[det]["fn"]   += 1

    return {
        "overall":     _metrics(overall_tp, overall_fp, overall_fn),
        "by_detector": {
            det: _metrics(v["tp"], v["fp"], v["fn"])
            for det, v in by_det.items()
        },
    }


# ─────────────────────────────────────────────
# Step 4 — Healing score
# ─────────────────────────────────────────────

def healing_score(
    manifest:  dict,
    before_df,   # pd.DataFrame — corrupted
    after_df,    # pd.DataFrame — healed
) -> dict:
    """
    Measure how many injected corruptions were actually fixed.

    Per-injection-unit healing rate = fixed_rows / injected_rows.

    Returns:
        {
          "overall_healing_rate": float,
          "by_injection": [
              {injection_type, column, injected_rows,
               fixed_rows, healing_rate, method}
          ]
        }
    """
    import pandas as pd

    results = []
    total_injected = 0
    total_fixed    = 0

    for inj in manifest.get("injections", []):
        inj_type = inj["injection_type"]

        if inj_type == "nulls":
            for detail in inj.get("details", []):
                col   = detail["column"]
                n_inj = detail.get("rows_injected", 0)
                if col not in before_df.columns or col not in after_df.columns:
                    results.append({
                        "injection_type": inj_type, "column": col,
                        "injected_rows": n_inj, "fixed_rows": 0,
                        "healing_rate": 0.0, "method": "null_fill",
                        "note": "column missing in healed df",
                    })
                    total_injected += n_inj
                    continue
                # Rows that were null in before but filled in after
                was_null  = before_df[col].isna()
                now_filled = after_df[col].notna()
                fixed = int((was_null & now_filled).sum())
                rate  = fixed / n_inj if n_inj > 0 else 0.0
                results.append({
                    "injection_type": inj_type, "column": col,
                    "injected_rows": n_inj, "fixed_rows": fixed,
                    "healing_rate": round(rate, 4), "method": "null_fill",
                })
                total_injected += n_inj
                total_fixed    += fixed

        elif inj_type == "type_errors":
            for detail in inj.get("details", []):
                col   = detail["column"]
                n_inj = detail.get("rows_injected", 0)
                if col not in before_df.columns or col not in after_df.columns:
                    results.append({
                        "injection_type": inj_type, "column": col,
                        "injected_rows": n_inj, "fixed_rows": 0,
                        "healing_rate": 0.0, "method": "type_coerce",
                        "note": "column missing",
                    })
                    total_injected += n_inj
                    continue
                # Rows that were non-numeric in before but numeric in after
                before_col = pd.to_numeric(before_df[col], errors='coerce')
                after_col  = pd.to_numeric(after_df[col],  errors='coerce')
                was_broken = before_col.isna() & before_df[col].notna()
                now_fixed  = after_col.notna()
                fixed = int((was_broken & now_fixed).sum())
                rate  = fixed / n_inj if n_inj > 0 else 0.0
                results.append({
                    "injection_type": inj_type, "column": col,
                    "injected_rows": n_inj, "fixed_rows": fixed,
                    "healing_rate": round(rate, 4), "method": "type_coerce",
                })
                total_injected += n_inj
                total_fixed    += fixed

        elif inj_type == "outliers":
            for detail in inj.get("details", []):
                col       = detail["column"]
                bad_val   = detail["injected_value"]
                n_inj     = detail.get("rows_injected", 0)
                if col not in before_df.columns or col not in after_df.columns:
                    results.append({
                        "injection_type": inj_type, "column": col,
                        "injected_rows": n_inj, "fixed_rows": 0,
                        "healing_rate": 0.0, "method": "clamp",
                        "note": "column missing",
                    })
                    total_injected += n_inj
                    continue
                # Rows that had the bad value before, and a different value after
                had_bad = (before_df[col] == bad_val)
                changed  = (after_df[col] != bad_val) | after_df[col].isna()
                fixed    = int((had_bad & changed).sum())
                rate     = fixed / n_inj if n_inj > 0 else 0.0
                results.append({
                    "injection_type": inj_type, "column": col,
                    "injected_rows": n_inj, "fixed_rows": fixed,
                    "healing_rate": round(rate, 4), "method": "clamp",
                })
                total_injected += n_inj
                total_fixed    += fixed

        elif inj_type == "schema_drift":
            details = inj.get("details", {})
            for old_col, new_col in details.get("renamed", {}).items():
                n_inj = manifest.get("source_rows", 0)
                # Fixed if original column name is back in after_df
                fixed = n_inj if old_col in after_df.columns else 0
                rate  = 1.0 if fixed > 0 else 0.0
                results.append({
                    "injection_type": inj_type,
                    "column": f"{new_col}→{old_col}",
                    "injected_rows": n_inj, "fixed_rows": fixed,
                    "healing_rate": round(rate, 4), "method": "rename",
                })
                total_injected += n_inj
                total_fixed    += fixed

        elif inj_type == "duplicates":
            n_inj = inj.get("total_rows_affected", 0)
            fixed = max(0, len(before_df) - len(after_df))
            rate  = fixed / n_inj if n_inj > 0 else 0.0
            results.append({
                "injection_type": inj_type, "column": "__all__",
                "injected_rows": n_inj, "fixed_rows": fixed,
                "healing_rate": round(rate, 4), "method": "dedup",
            })
            total_injected += n_inj
            total_fixed    += fixed

    overall = round(total_fixed / total_injected, 4) if total_injected > 0 else 0.0

    return {
        "overall_healing_rate": overall,
        "total_injected_rows":  total_injected,
        "total_fixed_rows":     total_fixed,
        "by_injection":         results,
    }


# ─────────────────────────────────────────────
# Step 5 — Full evaluation report
# ─────────────────────────────────────────────

def evaluate(
    manifest:         dict,
    diagnosis_report: dict,
    before_df,
    after_df,
) -> dict:
    """
    Run the full evaluation: detection quality + healing quality.

    Args:
        manifest:         BugInjector manifest (second return value of inject_all())
        diagnosis_report: Dict returned by diagnoser.diagnose()
        before_df:        Corrupted DataFrame (pipeline input)
        after_df:         Healed DataFrame (pipeline output)

    Returns:
        Full evaluation report dict.
    """
    diagnoses = diagnosis_report.get("diagnoses", [])

    matches    = match_injections_to_detections(manifest, diagnoses)
    pr_metrics = precision_recall_f1(matches)
    heal       = healing_score(manifest, before_df, after_df)

    return {
        "batch_id":          manifest.get("batch_id"),
        "source_rows":       manifest.get("source_rows"),
        "injection_types":   manifest.get("injection_types", []),
        "detection":         pr_metrics,
        "matches":           matches,
        "healing":           heal,
    }


# ─────────────────────────────────────────────
# Pretty printer
# ─────────────────────────────────────────────

def print_report(report: dict) -> None:
    """Print a compact evaluation summary."""
    det     = report["detection"]["overall"]
    heal    = report["healing"]

    print(f"\n{'='*65}")
    print(f"  EVALUATION REPORT — {report.get('batch_id', 'unknown')}")
    print(f"{'─'*65}")
    print(f"  Injected types : {', '.join(report.get('injection_types', []))}")
    print(f"{'─'*65}")
    print(f"  DETECTION QUALITY")
    print(f"    TP / FP / FN  : {det['tp']} / {det['fp']} / {det['fn']}")
    print(f"    Precision     : {det['precision']:.3f}")
    print(f"    Recall        : {det['recall']:.3f}")
    print(f"    F1            : {det['f1']:.3f}")
    print(f"{'─'*65}")
    print(f"  HEALING QUALITY")
    print(f"    Injected rows : {heal['total_injected_rows']:,}")
    print(f"    Fixed rows    : {heal['total_fixed_rows']:,}")
    print(f"    Healing rate  : {heal['overall_healing_rate']:.1%}")
    print(f"{'─'*65}")
    print(f"  Per-injection healing:")
    for r in heal["by_injection"]:
        bar = "█" * int(r["healing_rate"] * 10)
        print(f"    {r['injection_type']:<14} {r['column']:<28} "
              f"{r['healing_rate']:5.1%}  {bar}")
    print(f"{'─'*65}")
    print(f"  Per-detector F1:")
    for det_name, m in report["detection"]["by_detector"].items():
        print(f"    {det_name.replace('_detection',''):<22} "
              f"P={m['precision']:.2f}  R={m['recall']:.2f}  F1={m['f1']:.2f}  "
              f"(TP={m['tp']} FP={m['fp']} FN={m['fn']})")
    print(f"{'='*65}")
