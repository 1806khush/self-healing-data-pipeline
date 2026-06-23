"""
src/agents/reporter_agent.py

Reporter Agent — LangGraph node that wraps src/agents/reporter.py.

This is the fourth (final) node in the Self-Healing Pipeline StateGraph:

    monitor_node → diagnoser_node → fixer_node → reporter_node

Responsibilities:
  1. Read monitor_report, diagnosis_report, fixer_report from PipelineState
  2. Call reporter.generate_report() to produce a plain-English summary
  3. Write final_report back to state
  4. On any exception, set state['error'] — orchestrator routes to error branch

State reads:  monitor_report, diagnosis_report, fixer_report,
              batch_id, pass_number
State writes: final_report  (on success)
              error          (on failure)

Design:
  reporter.generate_report() is rule-based (no LLM calls in Week 3).
  In Week 4 (Day 22) this module will be updated to call an LLM backend
  (Ollama or Claude API) for richer natural-language summaries.
  The node interface is identical in both versions.

Usage — direct call:
    from src.agents.reporter_agent import reporter_node
    from src.agents.graph_state    import make_initial_state

    state = make_initial_state(df, profile, batch_id='b001')
    state.update(monitor_node(state))
    state.update(diagnoser_node(state))
    state.update(fixer_node(state))
    result = reporter_node(state)
    print(result['final_report'])

Usage — via 4-node graph:
    from src.agents.reporter_agent import make_reporter_graph

    graph       = make_reporter_graph()
    final_state = graph.invoke(make_initial_state(df, profile))
    print(final_state['final_report'])
"""

from __future__ import annotations

from src.agents import reporter
from src.agents import reporter_llm
from src.agents.graph_state import PipelineState


# ─────────────────────────────────────────────────────────────
# Reporter node
# ─────────────────────────────────────────────────────────────

def reporter_node(state: PipelineState) -> PipelineState:
    """
    LangGraph node: generate a plain-English healing summary.

    Args:
        state: PipelineState — must contain a non-None 'fixer_report'.
               monitor_report and diagnosis_report may be None (handled
               defensively inside reporter.generate_report()).

    Returns:
        Partial PipelineState with 'final_report' set on success,
        or 'error' set on failure.
    """
    # ── Guard: skip if a previous node already errored ──────
    if state.get("error"):
        return {}

    try:
        fixer_report = state["fixer_report"]

        if fixer_report is None:
            raise ValueError(
                "fixer_report is None — fixer_node must run before reporter_node"
            )

        monitor_report   = state.get("monitor_report")
        diagnosis_report = state.get("diagnosis_report")
        batch_id         = state.get("batch_id", "unknown")
        pass_number      = state.get("pass_number", 1)

        text = reporter.generate_report(
            monitor_report,
            diagnosis_report,
            fixer_report,
            batch_id=batch_id,
            pass_number=pass_number,
        )

        return {"final_report": text}

    except Exception as exc:  # noqa: BLE001
        return {"error": f"reporter_node failed: {exc}"}


# ─────────────────────────────────────────────────────────────
# Convenience: 4-node graph for integration testing
# ─────────────────────────────────────────────────────────────

def make_reporter_graph():
    """
    Build and compile the full 4-node StateGraph:
        monitor → diagnoser → fixer → reporter

    This is the complete single-pass healing pipeline.
    The iterative multi-pass Orchestrator (Day 21) wraps this graph in
    a loop and uses pass_number + healed_df to chain passes.

    Returns:
        A compiled LangGraph CompiledStateGraph ready for .invoke()
    """
    from langgraph.graph import StateGraph, END

    from src.agents.monitor_agent   import monitor_node
    from src.agents.diagnoser_agent import diagnoser_node
    from src.agents.fixer_agent     import fixer_node

    graph = StateGraph(PipelineState)
    graph.add_node("monitor",   monitor_node)
    graph.add_node("diagnoser", diagnoser_node)
    graph.add_node("fixer",     fixer_node)
    graph.add_node("reporter",  reporter_node)
    graph.set_entry_point("monitor")
    graph.add_edge("monitor",   "diagnoser")
    graph.add_edge("diagnoser", "fixer")
    graph.add_edge("fixer",     "reporter")
    graph.add_edge("reporter",  END)
    return graph.compile()


# ─────────────────────────────────────────────────────────────
# LLM reporter node + graph (Day 22)
# ─────────────────────────────────────────────────────────────

def reporter_llm_node(state: PipelineState) -> PipelineState:
    """
    LangGraph node: generate a plain-English healing summary using a local LLM.

    Identical interface to reporter_node; calls reporter_llm.generate_report()
    instead of the rule-based reporter.generate_report().  Falls back to the
    rule-based output automatically if Ollama is unavailable — the pipeline
    always produces a final_report.

    Args:
        state: PipelineState — must contain a non-None 'fixer_report'.

    Returns:
        Partial PipelineState with 'final_report' set on success,
        or 'error' set on failure.
    """
    if state.get("error"):
        return {}

    try:
        fixer_report = state["fixer_report"]

        if fixer_report is None:
            raise ValueError(
                "fixer_report is None — fixer_node must run before reporter_llm_node"
            )

        text = reporter_llm.generate_report(
            state.get("monitor_report"),
            state.get("diagnosis_report"),
            fixer_report,
            batch_id=state.get("batch_id", "unknown"),
            pass_number=state.get("pass_number", 1),
        )

        return {"final_report": text}

    except Exception as exc:  # noqa: BLE001
        return {"error": f"reporter_llm_node failed: {exc}"}


def make_reporter_llm_graph():
    """
    Build and compile a 4-node StateGraph using the LLM reporter:
        monitor → diagnoser → fixer → reporter_llm

    Uses reporter_llm_node (Ollama-backed with rule-based fallback).
    Drop-in replacement for make_reporter_graph() — same state I/O.

    Returns:
        A compiled LangGraph CompiledStateGraph ready for .invoke()
    """
    from langgraph.graph import StateGraph, END

    from src.agents.monitor_agent   import monitor_node
    from src.agents.diagnoser_agent import diagnoser_node
    from src.agents.fixer_agent     import fixer_node

    graph = StateGraph(PipelineState)
    graph.add_node("monitor",      monitor_node)
    graph.add_node("diagnoser",    diagnoser_node)
    graph.add_node("fixer",        fixer_node)
    graph.add_node("reporter_llm", reporter_llm_node)
    graph.set_entry_point("monitor")
    graph.add_edge("monitor",      "diagnoser")
    graph.add_edge("diagnoser",    "fixer")
    graph.add_edge("fixer",        "reporter_llm")
    graph.add_edge("reporter_llm", END)
    return graph.compile()
