"""
src/agents/monitor_agent.py

Monitor Agent — LangGraph node that wraps src/detection/monitor.py.

This is the first node in the Self-Healing Pipeline StateGraph:

    monitor_node → diagnoser_node → fixer_node → reporter_node

Responsibilities:
  1. Read the input batch (DataFrame) and baseline profile from PipelineState
  2. Call monitor.run() to run all 5 detectors and produce a unified issue report
  3. Write the monitor_report back to state
  4. On any exception, set state['error'] and return immediately — downstream
     nodes check for this and skip their work

State reads:  batch, profile, batch_id
State writes: monitor_report  (on success)
              error            (on failure)

Usage — direct call (no graph overhead, useful in tests):
    from src.agents.monitor_agent import monitor_node
    from src.agents.graph_state import make_initial_state

    state  = make_initial_state(df, profile, batch_id='b001')
    result = monitor_node(state)
    report = result['monitor_report']

Usage — via graph (Days 17+ single-node, Day 21 full pipeline):
    from src.agents.monitor_agent import make_monitor_graph

    graph       = make_monitor_graph()
    final_state = graph.invoke(make_initial_state(df, profile))
    report      = final_state['monitor_report']
"""

from __future__ import annotations

from datetime import datetime, timezone

import pandas as pd

from src.detection import monitor
from src.agents.graph_state import PipelineState


# ─────────────────────────────────────────────────────────────
# Monitor node
# ─────────────────────────────────────────────────────────────

def monitor_node(state: PipelineState) -> PipelineState:
    """
    LangGraph node: run all 5 detectors on the current batch.

    Args:
        state: PipelineState — must contain 'batch' and 'profile'.
               'batch_id' is optional (auto-generated if absent).

    Returns:
        Partial PipelineState with 'monitor_report' set on success,
        or 'error' set on failure.
    """
    # ── Guard: skip if a previous node already errored ──────
    if state.get("error"):
        return {}

    try:
        df: pd.DataFrame = state["batch"]
        profile: dict    = state["profile"]
        batch_id: str    = state.get(
            "batch_id",
            f"batch_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}",
        )

        # ── Use healed_df if available (iterative passes 2+) ──
        # On pass 1, healed_df is None → use raw batch.
        # On later passes the Fixer has already repaired the DataFrame.
        _healed = state.get("healed_df")
        working_df = _healed if _healed is not None else df

        report = monitor.run(working_df, profile, batch_id=batch_id)

        return {"monitor_report": report}

    except Exception as exc:  # noqa: BLE001
        return {"error": f"monitor_node failed: {exc}"}


# ─────────────────────────────────────────────────────────────
# Convenience: single-node graph for isolation testing
# ─────────────────────────────────────────────────────────────

def make_monitor_graph():
    """
    Build and compile a single-node StateGraph containing only the
    Monitor node.

    Useful for:
      - Day 17 isolation tests
      - Verifying that monitor_node integrates correctly with LangGraph
        before the full 4-node pipeline is assembled on Day 21

    Returns:
        A compiled LangGraph CompiledStateGraph ready for .invoke()
    """
    from langgraph.graph import StateGraph, END

    graph = StateGraph(PipelineState)
    graph.add_node("monitor", monitor_node)
    graph.set_entry_point("monitor")
    graph.add_edge("monitor", END)
    return graph.compile()
