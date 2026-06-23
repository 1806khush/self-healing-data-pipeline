"""
src/agents/fixer_agent.py

Fixer Agent — LangGraph node that wraps src/repair/fixer.py.

This is the third node in the Self-Healing Pipeline StateGraph:

    monitor_node → diagnoser_node → fixer_node → reporter_node

Responsibilities:
  1. Choose the working DataFrame: healed_df (pass 2+) or batch (pass 1)
  2. Read diagnosis_report and allow_approval_override from PipelineState
  3. Call fixer.fix() to apply deterministic repairs
  4. Write fixer_report and healed_df back to state
  5. On any exception, set state['error'] — downstream nodes will skip

State reads:  diagnosis_report, batch, healed_df (optional),
              allow_approval_override
State writes: fixer_report   (on success)
              healed_df      (on success)
              error          (on failure)

Design:
  fixer.fix() is fully deterministic — no LLM calls.
  The Fixer applies every diagnosis in the action_plan that:
    • is not a no-op advisory
    • passes the approval gate (requires_approval=False OR
      allow_approval_override=True)
  Fixes below APPROVAL_THRESHOLD (0.85) are skipped into approval_queue
  unless allow_approval_override=True.

  Pass 2+ iterative behaviour:
    When healed_df is already set in state (by a previous pass), the Fixer
    operates on healed_df rather than the original batch.  This enables the
    iterative Orchestrator (Day 21) to chain multiple passes without copying
    the DataFrame explicitly.

Usage — direct call:
    from src.agents.fixer_agent import fixer_node
    from src.agents.diagnoser_agent import diagnoser_node
    from src.agents.monitor_agent import monitor_node
    from src.agents.graph_state import make_initial_state

    state = make_initial_state(df, profile, batch_id='b001')
    state.update(monitor_node(state))
    state.update(diagnoser_node(state))
    result = fixer_node(state)
    healed = result['healed_df']
    report = result['fixer_report']

Usage — via 3-node graph:
    from src.agents.fixer_agent import make_fixer_graph

    graph       = make_fixer_graph()
    final_state = graph.invoke(make_initial_state(df, profile))
    healed      = final_state['healed_df']
    report      = final_state['fixer_report']
"""

from __future__ import annotations

from src.repair import fixer
from src.agents.graph_state import PipelineState


# ─────────────────────────────────────────────────────────────
# Fixer node
# ─────────────────────────────────────────────────────────────

def fixer_node(state: PipelineState) -> PipelineState:
    """
    LangGraph node: apply deterministic repairs from the action plan.

    Pass 1: operates on state['batch'].
    Pass 2+: operates on state['healed_df'] (from a prior fixer pass).

    Args:
        state: PipelineState — must contain 'diagnosis_report' and 'batch'
               (or 'healed_df' on pass 2+).
               diagnosis_report must not be None (diagnoser_node must have run).

    Returns:
        Partial PipelineState with 'fixer_report' and 'healed_df' set on success,
        or 'error' set on failure.
    """
    # ── Guard: skip if a previous node already errored ──────
    if state.get("error"):
        return {}

    try:
        diagnosis_report = state["diagnosis_report"]

        if diagnosis_report is None:
            raise ValueError(
                "diagnosis_report is None — "
                "diagnoser_node must run before fixer_node"
            )

        # ── Choose working DataFrame ─────────────────────────
        # Pass 1: use original batch
        # Pass 2+: use healed_df produced by the previous fixer pass
        _healed = state.get("healed_df")
        working_df = _healed if _healed is not None else state["batch"]

        allow_override: bool = bool(state.get("allow_approval_override", False))

        healed_df, repair_report = fixer.fix(
            working_df, diagnosis_report, allow_override
        )

        return {
            "fixer_report": repair_report,
            "healed_df":    healed_df,
        }

    except Exception as exc:  # noqa: BLE001
        return {"error": f"fixer_node failed: {exc}"}


# ─────────────────────────────────────────────────────────────
# Convenience: 3-node graph for isolation testing
# ─────────────────────────────────────────────────────────────

def make_fixer_graph():
    """
    Build and compile a 3-node StateGraph: monitor → diagnoser → fixer.

    Useful for:
      - Day 19 isolation tests
      - Verifying end-to-end healing before the Reporter and Orchestrator
        nodes are added (Days 20–21)

    Returns:
        A compiled LangGraph CompiledStateGraph ready for .invoke()
    """
    from langgraph.graph import StateGraph, END

    from src.agents.monitor_agent   import monitor_node
    from src.agents.diagnoser_agent import diagnoser_node

    graph = StateGraph(PipelineState)
    graph.add_node("monitor",   monitor_node)
    graph.add_node("diagnoser", diagnoser_node)
    graph.add_node("fixer",     fixer_node)
    graph.set_entry_point("monitor")
    graph.add_edge("monitor",   "diagnoser")
    graph.add_edge("diagnoser", "fixer")
    graph.add_edge("fixer",     END)
    return graph.compile()
