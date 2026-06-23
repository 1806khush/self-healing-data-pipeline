"""
src/agents/orchestrator_agent.py

Orchestrator Agent — the routing hub that drives the iterative healing loop.

This is the fifth (and final) node in the Self-Healing Pipeline StateGraph,
sitting after the Reporter and wiring the conditional "loop or stop" edge:

    ┌─────────────────────────────────────────────────────────────────┐
    │  monitor → diagnoser → fixer → reporter → orchestrator          │
    │      ↑___________________________|             │                 │
    │                     (continue)                 │                 │
    │                                             (end)               │
    │                                              END                 │
    └─────────────────────────────────────────────────────────────────┘

Responsibilities:
  orchestrator_node:
    1. Increment pass_number by 1 (tracks how many passes have run)
    2. Return {} immediately on prior error (skip increment)

  should_continue:
    1. Check orchestrator.is_converged(fixer_report, next_pass_number)
    2. Return "end"      → graph terminates at END
    3. Return "continue" → graph loops back to monitor_node

  make_orchestrator_graph:
    • Compiles the complete 5-node iterative StateGraph
    • Uses add_conditional_edges to wire the loop

State reads:  error, fixer_report, pass_number
State writes: pass_number  (on success; +1 per pass)

Design:
  orchestrator_node increments pass_number BEFORE should_continue is
  evaluated.  This means should_continue always sees the NEXT pass number,
  which it compares against MAX_PASSES.  Example trace:

    Pass 1 completes → orchestrator sets pass_number=2
    should_continue:  fixer applied 2 fixes → "continue"
    Pass 2 completes → orchestrator sets pass_number=3
    should_continue:  fixer applied 0 fixes → "end" → END

  Convergence condition: orchestrator.is_converged(fixer_report, pass_number)
  which returns True when applied==0 OR pass_number>MAX_PASSES OR
  fixer_report is None.

Usage — via 5-node iterative graph:
    from src.agents.orchestrator_agent import make_orchestrator_graph
    from src.agents.graph_state        import make_initial_state

    graph       = make_orchestrator_graph()
    final_state = graph.invoke(
        make_initial_state(df, profile, allow_approval_override=True)
    )
    print(final_state["final_report"])
    print(f"Converged in {final_state['pass_number'] - 1} pass(es)")
"""

from __future__ import annotations

from src.agents import orchestrator as orch_logic
from src.agents.graph_state import PipelineState


# ─────────────────────────────────────────────────────────────
# Re-export constant for callers who only import this module
# ─────────────────────────────────────────────────────────────

MAX_PASSES: int = orch_logic.MAX_PASSES


# ─────────────────────────────────────────────────────────────
# Orchestrator node
# ─────────────────────────────────────────────────────────────

def orchestrator_node(state: PipelineState) -> PipelineState:
    """
    LangGraph node: increment pass_number to track iteration count.

    This node runs after reporter_node on every pass.  Its only job is to
    advance the pass counter so that:
      • should_continue can enforce the MAX_PASSES safety cap
      • monitor_node, diagnoser_node, and reporter_node embed the correct
        pass number in their reports on the next iteration

    Args:
        state: PipelineState — reads 'error' and 'pass_number'.

    Returns:
        {"pass_number": current + 1} on success.
        {} (empty) if a prior error is set (nothing to increment).
    """
    # ── Guard: skip if a previous node already errored ──────
    if state.get("error"):
        return {}

    current: int = state.get("pass_number", 1)
    return {"pass_number": current + 1}


# ─────────────────────────────────────────────────────────────
# Conditional edge router
# ─────────────────────────────────────────────────────────────

def should_continue(state: PipelineState) -> str:
    """
    LangGraph conditional edge function: decide whether to loop or stop.

    Called immediately after orchestrator_node — so pass_number in state is
    already the NEXT pass number (incremented by orchestrator_node).

    Returns:
        "end"      — route to END (converged or errored)
        "continue" — route back to monitor (another pass needed)
    """
    if state.get("error"):
        return "end"

    fixer_report = state.get("fixer_report")
    next_pass    = state.get("pass_number", 1)   # already incremented

    if orch_logic.is_converged(fixer_report, next_pass):
        return "end"

    return "continue"


# ─────────────────────────────────────────────────────────────
# Full iterative 5-node graph
# ─────────────────────────────────────────────────────────────

def make_orchestrator_graph():
    """
    Build and compile the complete 5-node iterative StateGraph:

        monitor → diagnoser → fixer → reporter → orchestrator
            ↑____________________________|             │
                       (continue)                   (end)
                                                     END

    The graph drives itself to convergence: each pass heals some issues,
    the orchestrator checks whether any fixes were applied, and either
    loops back for another pass or terminates.

    Returns:
        A compiled LangGraph CompiledStateGraph ready for .invoke().

    Example:
        graph       = make_orchestrator_graph()
        final_state = graph.invoke(make_initial_state(df, profile))
        # final_state["healed_df"]   — fully healed DataFrame
        # final_state["pass_number"] — passes_completed + 1
        # final_state["final_report"] — reporter summary from last pass
    """
    from langgraph.graph import StateGraph, END

    from src.agents.monitor_agent   import monitor_node
    from src.agents.diagnoser_agent import diagnoser_node
    from src.agents.fixer_agent     import fixer_node
    from src.agents.reporter_agent  import reporter_node

    graph = StateGraph(PipelineState)

    # ── Nodes ────────────────────────────────────────────────
    graph.add_node("monitor",      monitor_node)
    graph.add_node("diagnoser",    diagnoser_node)
    graph.add_node("fixer",        fixer_node)
    graph.add_node("reporter",     reporter_node)
    graph.add_node("orchestrator", orchestrator_node)

    # ── Linear edges ─────────────────────────────────────────
    graph.set_entry_point("monitor")
    graph.add_edge("monitor",      "diagnoser")
    graph.add_edge("diagnoser",    "fixer")
    graph.add_edge("fixer",        "reporter")
    graph.add_edge("reporter",     "orchestrator")

    # ── Conditional edge: loop or stop ───────────────────────
    graph.add_conditional_edges(
        "orchestrator",
        should_continue,
        {
            "continue": "monitor",   # another pass
            "end":      END,         # converged (or error)
        },
    )

    return graph.compile()
