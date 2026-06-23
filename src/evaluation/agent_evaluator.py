"""
src/evaluation/agent_evaluator.py

Week 3 Evaluation Utilities — Day 23

Adapters that let the existing evaluator.py measure LangGraph agent pipeline
outputs with the same BugInjector manifests used by the Week 2 baseline.

Key design:
  • run_agent_single_pass()  — 4-node graph (one pass, like pipeline.run())
  • run_agent_iterative()    — 5-node graph (convergence loop, like run_iterative())
  • evaluate_agent_state()   — feeds PipelineState into evaluator.evaluate()
  • compare_week2_week3()    — runs both, returns side-by-side metrics

Evaluation notes
────────────────
Detection (F1):   measured on the SINGLE-PASS diagnosis_report.  This is fair
  because the Monitor and Diagnoser are identical between Week 2 and Week 3;
  only the orchestration layer differs.

Healing (rate):   measured by comparing state["batch"] (before) to
  state["healed_df"] (after).  For the iterative pipeline this is the FULLY
  healed DataFrame after all passes, which is the correct quantity to evaluate.

Usage
─────
    from src.utils.injector import BugInjector
    from src.evaluation.agent_evaluator import compare_week2_week3

    injector = BugInjector(seed=42)
    broken_df, manifest = injector.inject_all(clean_df, {"nulls": {"fare_amount": 0.10}})

    comparison = compare_week2_week3(broken_df, manifest, profile, batch_id="eval_001")
    print(comparison["week2"]["detection"]["overall"]["f1"])
    print(comparison["week3"]["detection"]["overall"]["f1"])
"""

from __future__ import annotations

import time

import pandas as pd

from src.agents.graph_state  import make_initial_state
from src.evaluation          import evaluator


# ─────────────────────────────────────────────────────────────
# Agent pipeline runners
# ─────────────────────────────────────────────────────────────

def run_agent_single_pass(
    df:              pd.DataFrame,
    profile:         dict,
    batch_id:        str  = "agent_batch",
    allow_override:  bool = True,
) -> dict:
    """
    Run the 4-node single-pass LangGraph pipeline.

    Equivalent to Week 2 pipeline.run() — one pass of
    monitor → diagnoser → fixer → reporter.

    Returns:
        Final PipelineState dict containing monitor_report,
        diagnosis_report, fixer_report, healed_df, final_report.
    """
    from src.agents.reporter_agent import make_reporter_graph

    graph = make_reporter_graph()
    state = make_initial_state(
        df, profile,
        batch_id=batch_id,
        allow_approval_override=allow_override,
    )
    return graph.invoke(state)


def run_agent_iterative(
    df:             pd.DataFrame,
    profile:        dict,
    batch_id:       str  = "agent_iter",
    allow_override: bool = True,
) -> dict:
    """
    Run the 5-node iterative LangGraph pipeline to convergence.

    Equivalent to Week 2 pipeline.run_iterative() — loops until
    fixer_report.summary.applied == 0 or MAX_PASSES is hit.

    Returns:
        Final PipelineState dict after convergence.  Note that
        diagnosis_report and fixer_report reflect the LAST pass
        (which had 0 repairs applied).  Use healed_df for healing
        evaluation — it is the fully healed DataFrame.
    """
    from src.agents.orchestrator_agent import make_orchestrator_graph

    graph = make_orchestrator_graph()
    state = make_initial_state(
        df, profile,
        batch_id=batch_id,
        allow_approval_override=allow_override,
    )
    return graph.invoke(state)


# ─────────────────────────────────────────────────────────────
# Evaluation adapter
# ─────────────────────────────────────────────────────────────

def evaluate_agent_state(
    manifest:    dict,
    agent_state: dict,
) -> dict:
    """
    Evaluate a LangGraph PipelineState against a BugInjector manifest.

    Uses:
      • agent_state["diagnosis_report"] for detection quality (F1)
      • agent_state["batch"]            as before_df (corrupted input)
      • agent_state["healed_df"]        as after_df  (repaired output)

    If healed_df is None (fixer never ran), before_df is used as after_df,
    which correctly reports 0 healing.

    Args:
        manifest:    BugInjector full_manifest (second value from inject_all()).
        agent_state: PipelineState dict from run_agent_single_pass() or
                     run_agent_iterative().

    Returns:
        evaluator.evaluate() result dict with "detection" and "healing" keys.
    """
    diagnosis_report = agent_state.get("diagnosis_report") or {"diagnoses": []}
    before_df        = agent_state["batch"]
    after_df         = agent_state.get("healed_df")
    if after_df is None:
        after_df = before_df

    return evaluator.evaluate(manifest, diagnosis_report, before_df, after_df)


# ─────────────────────────────────────────────────────────────
# Side-by-side comparison
# ─────────────────────────────────────────────────────────────

def compare_week2_week3(
    df_corrupted: pd.DataFrame,
    manifest:     dict,
    profile:      dict,
    batch_id:     str  = "compare",
    allow_override: bool = True,
) -> dict:
    """
    Run both the Week 2 rule-based pipeline and the Week 3 LangGraph agent
    on the same corrupted DataFrame, then evaluate and compare.

    Both use single-pass mode so detection is measured at the same stage.

    Args:
        df_corrupted:  Fault-injected DataFrame (output of BugInjector).
        manifest:      BugInjector manifest for the injected faults.
        profile:       Baseline profile dict.
        batch_id:      Identifier embedded in both pipeline reports.
        allow_override: Pass all items through the approval gate (default True).

    Returns:
        {
          "week2": {
              "eval":      evaluator result dict,
              "latency_s": float,
          },
          "week3": {
              "eval":      evaluator result dict,
              "latency_s": float,
              "state":     PipelineState,
          },
          "f1_match":          bool,   # |w2_f1 - w3_f1| < 0.001
          "healing_rate_match": bool,  # |w2_rate - w3_rate| < 0.001
        }
    """
    from src import pipeline as week2

    # ── Week 2: rule-based pipeline.run() ────────────────────────────────────
    t0 = time.perf_counter()
    w2_healed, w2_report = week2.run(
        df_corrupted, profile,
        batch_id=batch_id,
        allow_approval_override=allow_override,
    )
    t_w2 = round(time.perf_counter() - t0, 4)

    w2_diagnosis = w2_report.get("stages", {}).get("diagnoser", {"diagnoses": []})
    w2_eval      = evaluator.evaluate(manifest, w2_diagnosis, df_corrupted, w2_healed)

    # ── Week 3: LangGraph single-pass agent ───────────────────────────────────
    t0 = time.perf_counter()
    w3_state = run_agent_single_pass(
        df_corrupted, profile,
        batch_id=batch_id,
        allow_override=allow_override,
    )
    t_w3 = round(time.perf_counter() - t0, 4)

    w3_eval = evaluate_agent_state(manifest, w3_state)

    # ── Compare ───────────────────────────────────────────────────────────────
    w2_f1   = w2_eval["detection"]["overall"]["f1"]
    w3_f1   = w3_eval["detection"]["overall"]["f1"]
    w2_rate = w2_eval["healing"]["overall_healing_rate"]
    w3_rate = w3_eval["healing"]["overall_healing_rate"]

    return {
        "week2": {"eval": w2_eval, "latency_s": t_w2},
        "week3": {"eval": w3_eval, "latency_s": t_w3, "state": w3_state},
        "f1_match":           abs(w2_f1   - w3_f1)   < 0.001,
        "healing_rate_match": abs(w2_rate - w3_rate)  < 0.001,
    }
