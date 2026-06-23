"""
src/agents/orchestrator.py

Orchestrator convergence logic — pure functions, no LangGraph dependency.

This module is intentionally thin: it contains the convergence condition and
the MAX_PASSES safety limit.  Keeping it separate from the LangGraph node
means Day 22+ can swap the convergence rule (e.g., LLM-decided convergence)
without touching the graph wiring in orchestrator_agent.py.

Convergence rules:
  1. PRIMARY  — fixer_report.summary.applied == 0  (nothing was repaired)
  2. SAFETY   — next_pass_number > MAX_PASSES       (hard iteration cap)
  3. FALLBACK — fixer_report is None                (fixer never ran → stop)

Usage:
    from src.agents.orchestrator import is_converged, MAX_PASSES

    converged = is_converged(fixer_report, next_pass_number=3)
"""

from __future__ import annotations

# ─────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────

#: Hard cap on the number of healing passes per batch.
#: Prevents infinite loops when repairs are only partially effective.
MAX_PASSES: int = 10


# ─────────────────────────────────────────────────────────────
# Convergence logic
# ─────────────────────────────────────────────────────────────

def is_converged(
    fixer_report: dict | None,
    next_pass_number: int,
    max_passes: int = MAX_PASSES,
) -> bool:
    """
    Return True if the iterative pipeline should stop.

    Called by the LangGraph conditional edge *after* orchestrator_node has
    already incremented pass_number, so ``next_pass_number`` is the number
    of the pass that *would* run next — not the one that just completed.

    Convergence is True when ANY of the following hold:
      • fixer_report is None  (fixer never ran — error path or first-run guard)
      • fixer_report.summary.applied == 0  (last pass fixed nothing → stable)
      • next_pass_number > max_passes       (iteration cap exceeded)

    Args:
        fixer_report:     The fixer_report dict from the last fixer_node run.
                          May be None if fixer_node did not run.
        next_pass_number: The pass_number AFTER orchestrator_node incremented
                          it.  E.g. after pass 1 this is 2; after pass 10 this
                          is 11.
        max_passes:       Override for the default MAX_PASSES cap.  Used in
                          tests to set a lower limit without monkey-patching
                          the module constant.

    Returns:
        True  → the Orchestrator should route to END.
        False → the Orchestrator should loop back to monitor.

    Examples:
        >>> is_converged({"summary": {"applied": 2}}, next_pass_number=2)
        False
        >>> is_converged({"summary": {"applied": 0}}, next_pass_number=2)
        True
        >>> is_converged({"summary": {"applied": 2}}, next_pass_number=11)
        True
        >>> is_converged(None, next_pass_number=1)
        True
    """
    if fixer_report is None:
        return True

    applied: int = fixer_report.get("summary", {}).get("applied", 0)

    # Primary convergence: nothing was repaired
    if applied == 0:
        return True

    # Safety cap: next pass would exceed the limit
    if next_pass_number > max_passes:
        return True

    return False
