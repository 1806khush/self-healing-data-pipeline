"""
src/agents/graph_state.py

Shared state schema for the LangGraph Self-Healing Pipeline.

PipelineState is the TypedDict that flows between every node in the graph:

    Monitor → Diagnoser → Fixer → Reporter
         ↑_____________________________|   (iterative loop via Orchestrator)

Each node receives the full state and returns a dict of only the keys it
updates.  Unchanged keys flow through automatically — LangGraph merges the
returned dict into the current state.

Design decisions recorded here (Day 16):
  1. Use TypedDict (total=False) so nodes can write partial updates without
     having to carry every field at every step.
  2. Store DataFrames as pd.DataFrame objects — LangGraph state is in-process
     Python; we are not serialising to JSON between nodes.
  3. `pass_number` enables the iterative Orchestrator (built in Week 2) to
     control convergence without breaking the single-pass interface.
  4. `error` is a sentinel: any node can set it; the Orchestrator routes to
     the error handler branch instead of continuing.
  5. `allow_approval_override` mirrors the same flag in pipeline.run() so the
     Week-3 agents are API-compatible with the Week-2 rule-based pipeline.

Agent → function mapping
────────────────────────
Node name        Wraps                               Module
─────────────────────────────────────────────────────────────────────────────
monitor          monitor.run(df, profile, batch_id)  src/detection/monitor.py
diagnoser        diagnoser.diagnose(monitor_report,  src/agents/diagnoser.py
                   profile)
fixer            fixer.fix(healed_df, action_plan,   src/repair/fixer.py
                   allow_approval_override)
reporter         (LLM or rule-based summary)         src/agents/reporter.py  ← Day 20
orchestrator     StateGraph routing logic            src/agents/orchestrator.py ← Day 21
"""

from __future__ import annotations

from typing import Any

import pandas as pd

try:
    from typing import TypedDict
except ImportError:                        # Python < 3.8 safety net
    from typing_extensions import TypedDict  # type: ignore[assignment]


# ─────────────────────────────────────────────────────────────
# Shared pipeline state
# ─────────────────────────────────────────────────────────────

class PipelineState(TypedDict, total=False):
    """
    Shared state dict passed between all nodes in the Self-Healing Pipeline
    StateGraph.

    Fields
    ──────
    Inputs (set by caller before graph.invoke):
        batch                 : pd.DataFrame  — raw input batch
        profile               : dict          — baseline profile
        batch_id              : str           — unique batch identifier
        log_dir               : str | None    — directory for audit JSONL logs
        allow_approval_override: bool         — bypass approval gate when True

    Inter-node outputs (written by each node, read by downstream nodes):
        monitor_report        : dict | None   — Monitor node output
        diagnosis_report      : dict | None   — Diagnoser node output
        fixer_report          : dict | None   — Fixer node output
        healed_df             : pd.DataFrame | None  — DataFrame after repairs

    Final output (written by Reporter node):
        final_report          : str | None    — plain-English healing summary

    Orchestration:
        pass_number           : int           — current iteration (starts at 1)
        error                 : str | None    — set on node failure; triggers error branch
    """

    # ── Inputs ────────────────────────────────────────────────
    batch:                  pd.DataFrame
    profile:                dict
    batch_id:               str
    log_dir:                Any          # str | Path | None
    allow_approval_override: bool

    # ── Inter-node outputs ────────────────────────────────────
    monitor_report:    dict | None
    diagnosis_report:  dict | None
    fixer_report:      dict | None
    healed_df:         pd.DataFrame | None

    # ── Final output ──────────────────────────────────────────
    final_report:      str | None

    # ── Orchestration ─────────────────────────────────────────
    pass_number:       int
    error:             str | None


# ─────────────────────────────────────────────────────────────
# Required input keys (validated by build helpers)
# ─────────────────────────────────────────────────────────────

REQUIRED_INPUT_KEYS: tuple[str, ...] = ("batch", "profile")

INTER_NODE_KEYS: tuple[str, ...] = (
    "monitor_report",
    "diagnosis_report",
    "fixer_report",
    "healed_df",
)

ALL_STATE_KEYS: tuple[str, ...] = (
    # inputs
    "batch", "profile", "batch_id", "log_dir", "allow_approval_override",
    # inter-node
    "monitor_report", "diagnosis_report", "fixer_report", "healed_df",
    # final
    "final_report",
    # orchestration
    "pass_number", "error",
)


# ─────────────────────────────────────────────────────────────
# Helper: build a minimal initial state
# ─────────────────────────────────────────────────────────────

def make_initial_state(
    batch: pd.DataFrame,
    profile: dict,
    batch_id: str | None = None,
    log_dir: Any = None,
    allow_approval_override: bool = False,
) -> PipelineState:
    """
    Return a fully initialised PipelineState ready to pass to graph.invoke().

    All inter-node and output keys are set to None / 0 so nodes can safely
    read them without KeyError even on the first pass.

    Args:
        batch:                   Input DataFrame.
        profile:                 Baseline profile dict.
        batch_id:                Optional human-readable batch label.
        log_dir:                 Optional path for audit logs.
        allow_approval_override: When True all fixes are auto-applied.

    Returns:
        PipelineState dict with all keys populated.
    """
    from datetime import datetime, timezone

    bid = batch_id or f"batch_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"

    return PipelineState(
        # inputs
        batch=batch,
        profile=profile,
        batch_id=bid,
        log_dir=log_dir,
        allow_approval_override=allow_approval_override,
        # inter-node (empty until each node runs)
        monitor_report=None,
        diagnosis_report=None,
        fixer_report=None,
        healed_df=None,
        # final
        final_report=None,
        # orchestration
        pass_number=1,
        error=None,
    )
