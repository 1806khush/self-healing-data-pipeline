"""
src/agents/reporter.py

Rule-based Reporter — generates a plain-English healing summary from the
three pipeline reports produced by Monitor, Diagnoser, and Fixer.

This is the pure-logic layer, decoupled from LangGraph state.  In Week 4
(Day 22) this module will be swapped for an LLM-backed version that calls
Ollama or the Claude API; the interface stays identical.

Usage:
    from src.agents.reporter import generate_report

    text = generate_report(
        monitor_report,
        diagnosis_report,
        fixer_report,
        batch_id="batch_001",
        pass_number=1,
    )
    print(text)

Output format (plain text, human-readable):
    ============================================================
      Pipeline Healing Report — <batch_id>  (Pass <N>)
    ============================================================

    [MONITOR]   <total_rows> rows scanned — <N> issue(s) detected
      HIGH     : <N>
      MEDIUM   : <N>
      Detectors: null_detection=1, outlier_detection=1

    [DIAGNOSER]  <N> diagnosis(es): <N> auto-apply, <N> require approval
      Strategies: impute_median(1), clamp_to_max(1)

    [FIXER]  <N> repair(s) applied, <N> held for approval, <N> advisory
      Columns repaired: fare_amount

    [RESULT]  <outcome sentence>
    ============================================================

Input schemas
─────────────
monitor_report keys used:
  total_rows    : int
  overall_passed: bool
  issue_summary : {total, critical, high, medium, low, by_detector}

diagnosis_report keys used:
  summary: {total_diagnoses, auto_apply, requires_approval, by_strategy}

fixer_report keys used:
  halted      : bool
  halt_reason : str | None
  summary     : {applied, skipped_approval, advisory, failed, columns_repaired}
"""

from __future__ import annotations

_SEP = "=" * 60


def generate_report(
    monitor_report: dict | None,
    diagnosis_report: dict | None,
    fixer_report: dict | None,
    *,
    batch_id: str = "unknown",
    pass_number: int = 1,
) -> str:
    """
    Produce a plain-English healing summary.

    All three report arguments are optional (defensive .get() throughout)
    so the reporter can emit a partial summary even when earlier nodes failed.
    The only hard requirement is that fixer_report is non-None — the node
    enforces this before calling generate_report().

    Args:
        monitor_report:   Output of monitor_node (may be None on error).
        diagnosis_report: Output of diagnoser_node (may be None on error).
        fixer_report:     Output of fixer_node (required — must be non-None).
        batch_id:         Batch identifier to embed in the header.
        pass_number:      Pipeline iteration number (1 on first pass).

    Returns:
        Multi-line plain-text report string.
    """
    lines: list[str] = []

    # ── Header ───────────────────────────────────────────────
    lines += [
        _SEP,
        f"  Pipeline Healing Report — {batch_id}  (Pass {pass_number})",
        _SEP,
        "",
    ]

    # ── Monitor section ───────────────────────────────────────
    mon       = monitor_report or {}
    iss_sum   = mon.get("issue_summary", {})
    total_rows   = mon.get("total_rows", "?")
    total_issues = iss_sum.get("total", 0)

    lines.append(
        f"[MONITOR]  {total_rows} rows scanned — {total_issues} issue(s) detected"
    )
    for sev in ("critical", "high", "medium", "low"):
        count = iss_sum.get(sev, 0)
        if count:
            lines.append(f"  {sev.upper():8}: {count}")

    by_det  = iss_sum.get("by_detector", {})
    active  = {k: v for k, v in by_det.items() if v > 0}
    if active:
        det_str = ", ".join(f"{k}={v}" for k, v in active.items())
        lines.append(f"  Detectors: {det_str}")

    # ── Diagnoser section ─────────────────────────────────────
    diag     = diagnosis_report or {}
    diag_sum = diag.get("summary", {})
    total_diag  = diag_sum.get("total_diagnoses", 0)
    auto_apply  = diag_sum.get("auto_apply", 0)
    req_appr    = diag_sum.get("requires_approval", 0)

    lines += [
        "",
        (
            f"[DIAGNOSER]  {total_diag} diagnosis(es): "
            f"{auto_apply} auto-apply, {req_appr} require approval"
        ),
    ]
    by_strat = diag_sum.get("by_strategy", {})
    if by_strat:
        strat_str = ", ".join(f"{s}({n})" for s, n in by_strat.items())
        lines.append(f"  Strategies: {strat_str}")

    # ── Fixer section ─────────────────────────────────────────
    fix      = fixer_report or {}
    fix_sum  = fix.get("summary", {})
    applied  = fix_sum.get("applied", 0)
    skipped  = fix_sum.get("skipped_approval", 0)
    advisory = fix_sum.get("advisory", 0)
    failed   = fix_sum.get("failed", 0)
    cols     = fix_sum.get("columns_repaired", [])
    halted      = fix.get("halted", False)
    halt_reason = fix.get("halt_reason")

    lines += [
        "",
        (
            f"[FIXER]  {applied} repair(s) applied, "
            f"{skipped} held for approval, {advisory} advisory"
        ),
    ]
    if cols:
        lines.append(f"  Columns repaired: {', '.join(cols)}")
    if failed:
        lines.append(f"  WARNING: {failed} repair(s) failed")
    if halted:
        lines.append(f"  PIPELINE HALTED: {halt_reason or 'unspecified'}")

    # ── Outcome ────────────────────────────────────────────────
    if total_issues == 0:
        outcome = "Batch is clean — no action required."
    elif halted:
        outcome = f"Pipeline halted: {halt_reason or 'see halt_reason'}."
    elif applied > 0 and skipped == 0:
        outcome = f"{applied} repair(s) applied autonomously."
    elif applied > 0 and skipped > 0:
        outcome = (
            f"{applied} repair(s) applied autonomously; "
            f"{skipped} item(s) held for human approval."
        )
    elif applied == 0 and skipped > 0:
        outcome = f"No repairs applied — {skipped} item(s) held for human approval."
    else:
        outcome = f"{applied} repair(s) applied."

    lines += [
        "",
        f"[RESULT]  {outcome}",
        _SEP,
    ]

    return "\n".join(lines)
