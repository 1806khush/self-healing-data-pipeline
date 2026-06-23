"""
src/agents/diagnoser_agent.py

Diagnoser Agent — LangGraph node that wraps src/agents/diagnoser.py.

This is the second node in the Self-Healing Pipeline StateGraph:

    monitor_node → diagnoser_node → fixer_node → reporter_node

Responsibilities:
  1. Read monitor_report and profile from PipelineState
  2. Call diagnoser.diagnose() to map every issue to a fix strategy
  3. Write the diagnosis_report back to state
  4. On any exception, set state['error'] — downstream nodes will skip

State reads:  monitor_report, profile
State writes: diagnosis_report  (on success)
              error              (on failure)

Design:
  diagnoser.diagnose() is fully deterministic — no LLM calls.
  "LLM suggests, deterministic code executes."
  The Diagnoser maps Monitor issues → fix strategies with confidence scores.
  Fixes below APPROVAL_THRESHOLD (0.85) are flagged requires_approval=True.
  The Fixer respects this flag; allow_approval_override bypasses it.

Usage — direct call:
    from src.agents.diagnoser_agent import diagnoser_node
    from src.agents.monitor_agent import monitor_node
    from src.agents.graph_state import make_initial_state

    state = make_initial_state(df, profile, batch_id='b001')
    state.update(monitor_node(state))
    result = diagnoser_node(state)
    report = result['diagnosis_report']

Usage — via 2-node graph:
    from src.agents.diagnoser_agent import make_diagnoser_graph

    graph       = make_diagnoser_graph()
    final_state = graph.invoke(make_initial_state(df, profile))
    report      = final_state['diagnosis_report']
"""

from __future__ import annotations

from src.agents import diagnoser
from src.agents.graph_state import PipelineState


# ─────────────────────────────────────────────────────────────
# Diagnoser node
# ─────────────────────────────────────────────────────────────

def diagnoser_node(state: PipelineState) -> PipelineState:
    """
    LangGraph node: map every monitor issue to a fix strategy.

    Args:
        state: PipelineState — must contain 'monitor_report' and 'profile'.
               monitor_report must not be None (monitor_node must have run).

    Returns:
        Partial PipelineState with 'diagnosis_report' set on success,
        or 'error' set on failure.
    """
    # ── Guard: skip if a previous node already errored ──────
    if state.get("error"):
        return {}

    try:
        monitor_report: dict = state["monitor_report"]
        profile: dict        = state["profile"]

        if monitor_report is None:
            raise ValueError(
                "monitor_report is None — monitor_node must run before diagnoser_node"
            )

        report = diagnoser.diagnose(monitor_report, profile)
        return {"diagnosis_report": report}

    except Exception as exc:  # noqa: BLE001
        return {"error": f"diagnoser_node failed: {exc}"}


# ─────────────────────────────────────────────────────────────
# Convenience: 2-node graph for isolation testing
# ─────────────────────────────────────────────────────────────

def make_diagnoser_graph():
    """
    Build and compile a 2-node StateGraph: monitor → diagnoser.

    Useful for:
      - Day 18 isolation tests
      - Verifying that diagnoser_node integrates with monitor_node
        before the full 4-node pipeline is assembled on Day 21

    Returns:
        A compiled LangGraph CompiledStateGraph ready for .invoke()
    """
    from langgraph.graph import StateGraph, END

    from src.agents.monitor_agent import monitor_node

    graph = StateGraph(PipelineState)
    graph.add_node("monitor", monitor_node)
    graph.add_node("diagnoser", diagnoser_node)
    graph.set_entry_point("monitor")
    graph.add_edge("monitor", "diagnoser")
    graph.add_edge("diagnoser", END)
    return graph.compile()
