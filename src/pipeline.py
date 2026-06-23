"""
src/pipeline.py

Rule-based Self-Healing Pipeline — Week 1 / Day 8 integration.

Wires the full detect → diagnose → fix cycle into a single run() call.

Agent architecture preview:
  This module is the non-agent, rule-based version of the pipeline.
  In Week 3 the same three stages become proper agents (Monitor, Diagnoser,
  Fixer) coordinated by the Orchestrator.  The interface and report schema
  are designed to carry forward unchanged.

Pipeline stages:
  1. Monitor   (src/detection/monitor.py)   — 4 detectors, unified issue report
  2. Diagnoser (src/agents/diagnoser.py)    — root-cause analysis, action plan
  3. Fixer     (src/repair/fixer.py)        — deterministic repairs, approval gate

Output schema (returned by run()):
{
    "batch_id":        str,
    "timestamp":       str (ISO 8601),
    "source_rows":     int,
    "healed_rows":     int,
    "overall_passed":  bool,     # True if Monitor passed after healing
    "halted":          bool,     # True if Fixer hit a halt_pipeline issue
    "stages": {
        "monitor":   { ...monitor report...   },
        "diagnoser": { ...diagnoser report... },
        "fixer":     { ...fixer report...     },
    },
    "summary": {
        "issues_detected":   int,
        "fixes_applied":     int,
        "fixes_held":        int,     # skipped_approval
        "advisories":        int,
        "fixes_failed":      int,
        "columns_repaired":  [str],
        "rows_dropped":      int,
    }
}
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src.detection import monitor
from src.agents import diagnoser
from src.repair import fixer
from src.utils.audit_logger import AuditLogger

# Default profile path — override via the profile argument
_DEFAULT_PROFILE = Path(__file__).parent.parent / "config" / "baseline_profile.json"


def _load_profile(profile_path: Path) -> dict:
    with open(profile_path, "r") as f:
        return json.load(f)


# ─────────────────────────────────────────────
# Main entry point
# ─────────────────────────────────────────────

def run(
    df: pd.DataFrame,
    profile: dict | None = None,
    profile_path: Path | str | None = None,
    batch_id: str | None = None,
    allow_approval_override: bool = False,
    log_dir: str | Path | None = None,
) -> tuple[pd.DataFrame, dict]:
    """
    Run the full rule-based self-healing pipeline on a DataFrame batch.

    Args:
        df:                      Incoming (potentially corrupted) DataFrame
        profile:                 Baseline profile dict.  If None, loaded from profile_path.
        profile_path:            Path to baseline_profile.json.  Defaults to config/
        batch_id:                Optional identifier for this batch
        allow_approval_override: Pass True to auto-apply low-confidence fixes
                                 (test mode only — never use in production)
        log_dir:                 Directory for audit log (logs/audit_log.jsonl).
                                 Pass None to disable logging (default).

    Returns:
        (healed_df, pipeline_report)
    """
    batch_id = batch_id or f"batch_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"

    if profile is None:
        path = Path(profile_path) if profile_path else _DEFAULT_PROFILE
        profile = _load_profile(path)

    timestamp = datetime.now(timezone.utc).isoformat()

    # ── Stage 1: Monitor ──
    monitor_report = monitor.run(df, profile, batch_id=batch_id)

    # ── Stage 2: Diagnoser ──
    diagnosis_report = diagnoser.diagnose(monitor_report, profile)

    # ── Stage 3: Fixer ──
    healed_df, repair_report = fixer.fix(
        df,
        diagnosis_report,
        allow_approval_override=allow_approval_override,
    )

    # ── Summary ──
    fixer_summary = repair_report["summary"]
    rows_dropped   = sum(
        r["rows_affected"]
        for r in repair_report["repairs"]
        if r["fix_strategy"] == "drop_rows" and r["status"] == "applied"
    )

    summary = {
        "issues_detected":  monitor_report["issue_summary"]["total"],
        "fixes_applied":    fixer_summary["applied"],
        "fixes_held":       fixer_summary["skipped_approval"],
        "advisories":       fixer_summary["advisory"],
        "fixes_failed":     fixer_summary["failed"],
        "columns_repaired": fixer_summary["columns_repaired"],
        "rows_dropped":     rows_dropped,
    }

    pipeline_report = {
        "batch_id":       batch_id,
        "timestamp":      timestamp,
        "source_rows":    len(df),
        "healed_rows":    len(healed_df),
        "overall_passed": monitor_report["overall_passed"],
        "halted":         repair_report["halted"],
        "stages": {
            "monitor":   monitor_report,
            "diagnoser": diagnosis_report,
            "fixer":     repair_report,
        },
        "summary": summary,
    }

    # ── Audit Log ──
    if log_dir is not None:
        logger = AuditLogger(log_dir=log_dir)
        logger.log_run(pipeline_report)
        logger.log_diagnoses(diagnosis_report)
        logger.log_repairs(repair_report)

    return healed_df, pipeline_report


# ─────────────────────────────────────────────
# Iterative entry point
# ─────────────────────────────────────────────

def run_iterative(
    df: pd.DataFrame,
    profile: dict | None = None,
    profile_path: Path | str | None = None,
    batch_id: str | None = None,
    allow_approval_override: bool = False,
    log_dir: str | Path | None = None,
    max_iterations: int = 5,
) -> tuple[pd.DataFrame, dict]:
    """
    Iterative self-healing pipeline.

    Runs Monitor → Diagnose → Fix repeatedly until one of:
      • Monitor finds no issues (converged)
      • Fixer triggers halt_pipeline
      • pass count reaches max_iterations

    This catches cascade effects invisible to a single pass — e.g. a schema
    rename fix in pass 1 exposes null issues in that column in pass 2.

    Args:
        df:                      Incoming (potentially corrupted) DataFrame
        profile:                 Baseline profile dict. If None, loaded from profile_path.
        profile_path:            Path to baseline_profile.json. Defaults to config/
        batch_id:                Optional identifier for this batch
        allow_approval_override: Auto-apply low-confidence fixes (test mode only)
        log_dir:                 Directory for audit log. None = disabled.
        max_iterations:          Hard cap on passes (default 5)

    Returns:
        (healed_df, iterative_report)

    Report schema:
    {
        "batch_id":     str,
        "timestamp":    str,
        "source_rows":  int,
        "healed_rows":  int,
        "total_passes": int,
        "converged":    bool,       # True if final pass found 0 issues
        "stop_reason":  str,        # "converged" | "halted" | "max_iterations"
        "iterations": [             # one entry per pass
            {
                "pass":              int,
                "issues_detected":   int,
                "fixes_applied":     int,
                "fixes_held":        int,
                "advisories":        int,
                "halted":            bool,
                "columns_repaired":  [str],
                "new_issue_keys":    [str],  # issues not seen in prior pass
            }
        ],
        "stages": { ... },          # stages from the FINAL pass
        "summary": {
            "total_issues_detected": int,
            "total_fixes_applied":   int,
            "total_fixes_held":      int,
            "total_advisories":      int,
            "total_rows_dropped":    int,
        }
    }
    """
    batch_id = batch_id or f"batch_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"

    if profile is None:
        path = Path(profile_path) if profile_path else _DEFAULT_PROFILE
        profile = _load_profile(path)

    timestamp = datetime.now(timezone.utc).isoformat()

    current_df = df.copy()
    iterations: list[dict] = []

    # Track issue keys seen in the previous pass to detect cascades
    prev_issue_keys: set[str] = set()

    # Aggregated counters across all passes
    total_issues    = 0
    total_applied   = 0
    total_held      = 0
    total_advisory  = 0
    total_dropped   = 0

    stop_reason     = "max_iterations"
    final_stages    = {}

    for pass_num in range(1, max_iterations + 1):
        pass_batch_id = f"{batch_id}_p{pass_num}"

        # ── Stage 1: Monitor ──
        monitor_report   = monitor.run(current_df, profile, batch_id=pass_batch_id)
        issues_detected  = monitor_report["issue_summary"]["total"]

        # ── Stage 2: Diagnose ──
        diagnosis_report = diagnoser.diagnose(monitor_report, profile)

        # ── Stage 3: Fix ──
        healed_df, repair_report = fixer.fix(
            current_df,
            diagnosis_report,
            allow_approval_override=allow_approval_override,
        )

        fixer_summary = repair_report["summary"]
        rows_dropped  = sum(
            r["rows_affected"]
            for r in repair_report["repairs"]
            if r["fix_strategy"] == "drop_rows" and r["status"] == "applied"
        )

        # Identify new issue keys (issues not seen in the prior pass)
        current_issue_keys: set[str] = {
            f"{d.get('detector')}::{d.get('column')}::{d.get('issue_type')}"
            for d in diagnosis_report.get("diagnoses", [])
        }
        new_keys = sorted(current_issue_keys - prev_issue_keys)

        # Record this pass
        iterations.append({
            "pass":             pass_num,
            "issues_detected":  issues_detected,
            "fixes_applied":    fixer_summary["applied"],
            "fixes_held":       fixer_summary["skipped_approval"],
            "advisories":       fixer_summary["advisory"],
            "halted":           repair_report["halted"],
            "columns_repaired": fixer_summary["columns_repaired"],
            "new_issue_keys":   new_keys,
        })

        # Update aggregates
        total_issues   += issues_detected
        total_applied  += fixer_summary["applied"]
        total_held     += fixer_summary["skipped_approval"]
        total_advisory += fixer_summary["advisory"]
        total_dropped  += rows_dropped

        # Stash final-pass stages for the report
        final_stages = {
            "monitor":   monitor_report,
            "diagnoser": diagnosis_report,
            "fixer":     repair_report,
        }

        # Audit log for this pass (optional)
        if log_dir is not None:
            pass_pipeline_report = {
                "batch_id":    pass_batch_id,
                "timestamp":   timestamp,
                "source_rows": len(current_df),
                "healed_rows": len(healed_df),
                "overall_passed": monitor_report["overall_passed"],
                "halted":      repair_report["halted"],
                "stages":      final_stages,
                "summary": {
                    "issues_detected":  issues_detected,
                    "fixes_applied":    fixer_summary["applied"],
                    "fixes_held":       fixer_summary["skipped_approval"],
                    "advisories":       fixer_summary["advisory"],
                    "fixes_failed":     fixer_summary["failed"],
                    "columns_repaired": fixer_summary["columns_repaired"],
                    "rows_dropped":     rows_dropped,
                },
            }
            logger = AuditLogger(log_dir=log_dir)
            logger.log_run(pass_pipeline_report)
            logger.log_diagnoses(diagnosis_report)
            logger.log_repairs(repair_report)

        # Advance state for next pass
        prev_issue_keys = current_issue_keys
        current_df = healed_df

        # ── Convergence checks ──
        if repair_report["halted"]:
            stop_reason = "halted"
            break

        # Converge when no fixes were *applied* this pass.
        #
        # Rationale:
        #   • Advisory issues (statistical_outlier, unknown issue types) are
        #     informational and never produce a fix — they recur every pass.
        #   • Held issues require human approval that won't arrive automatically —
        #     running more passes won't change their outcome.
        # In both cases, another pass cannot improve the data, so we stop.
        # "Converged" means the pipeline has done everything it can autonomously.
        if fixer_summary["applied"] == 0:
            stop_reason = "converged"
            break

    converged = stop_reason == "converged"

    iterative_report = {
        "batch_id":     batch_id,
        "timestamp":    timestamp,
        "source_rows":  len(df),
        "healed_rows":  len(current_df),
        "total_passes": len(iterations),
        "converged":    converged,
        "stop_reason":  stop_reason,
        "iterations":   iterations,
        "stages":       final_stages,
        "summary": {
            "total_issues_detected": total_issues,
            "total_fixes_applied":   total_applied,
            "total_fixes_held":      total_held,
            "total_advisories":      total_advisory,
            "total_rows_dropped":    total_dropped,
        },
    }

    return current_df, iterative_report


def print_iterative_report(report: dict) -> None:
    """Print a compact iterative pipeline summary."""
    s = report["summary"]
    icon = "✅" if report["converged"] else ("⛔" if report["stop_reason"] == "halted" else "⚠️ ")

    print(f"\n{'='*70}")
    print(f"  Iterative Pipeline — {report['batch_id']}")
    print(f"  Status      : {icon}  {report['stop_reason'].upper()}  "
          f"({report['total_passes']} pass{'es' if report['total_passes'] != 1 else ''})")
    print(f"  Rows in/out : {report['source_rows']:,} → {report['healed_rows']:,}")
    print(f"{'─'*70}")
    print(f"  Totals across all passes:")
    print(f"    Issues detected : {s['total_issues_detected']}")
    print(f"    Fixes applied   : {s['total_fixes_applied']}")
    print(f"    Held for review : {s['total_fixes_held']}")
    print(f"    Advisories      : {s['total_advisories']}")
    print(f"{'─'*70}")
    print(f"  Per-pass breakdown:")
    for it in report["iterations"]:
        halt_flag = " ⛔" if it["halted"] else ""
        new_flag  = f"  [+{len(it['new_issue_keys'])} new]" if it["new_issue_keys"] else ""
        print(f"    Pass {it['pass']}: "
              f"{it['issues_detected']} issues  "
              f"{it['fixes_applied']} fixed  "
              f"{it['fixes_held']} held"
              f"{halt_flag}{new_flag}")
    print(f"{'='*70}")


# ─────────────────────────────────────────────
# Pretty printer
# ─────────────────────────────────────────────

def print_report(pipeline_report: dict) -> None:
    """Print a compact pipeline summary."""
    s = pipeline_report["summary"]
    status = "✅ PASSED" if pipeline_report["overall_passed"] else "⚠️  ISSUES REMAIN"
    halt   = "  ⛔ HALTED" if pipeline_report["halted"] else ""

    print(f"\n{'='*70}")
    print(f"  Pipeline Report — {pipeline_report['batch_id']}{halt}")
    print(f"  Status          : {status}")
    print(f"  Rows in / out   : {pipeline_report['source_rows']:,} → "
          f"{pipeline_report['healed_rows']:,}"
          + (f"  ({s['rows_dropped']:,} dropped)" if s["rows_dropped"] else ""))
    print(f"{'─'*70}")
    print(f"  Issues detected : {s['issues_detected']}")
    print(f"  Fixes applied   : {s['fixes_applied']}")
    print(f"  Held for review : {s['fixes_held']}")
    print(f"  Advisory / no-op: {s['advisories']}")
    print(f"  Fixes failed    : {s['fixes_failed']}")
    if s["columns_repaired"]:
        print(f"  Columns repaired: {', '.join(s['columns_repaired'])}")
    print(f"{'='*70}")
