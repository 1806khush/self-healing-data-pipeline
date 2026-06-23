"""
src/simulation/stream_simulator.py

Live Stream Simulator — Day 24

Simulates a continuous data stream by generating batches from a base DataFrame
and feeding each one through the self-healing LangGraph agent pipeline.

Each "tick" of the stream:
  1. Sample a batch from the base DataFrame (with replacement)
  2. Randomly decide whether to inject faults (based on fault_rate)
  3. Run the 5-node iterative agent pipeline to convergence
  4. Record per-batch metrics

Usage
─────
    from src.simulation.stream_simulator import StreamSimulator

    sim = StreamSimulator(clean_df, profile, rng_seed=42)
    results = sim.run(n_batches=10, batch_size=300, fault_rate=0.6)
    report  = StreamSimulator.summary(results)

    print(f"Total applied fixes: {report['total_applied']}")
    print(f"All converged:       {report['all_converged']}")
    print(f"Avg passes/batch:    {report['avg_passes']}")
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd

from src.utils.injector import BugInjector


class StreamSimulator:
    """
    Simulates a live data stream through the self-healing agent pipeline.

    Attributes
    ----------
    FAULT_SCENARIOS : dict
        Mapping of scenario name → BugInjector config (None = clean batch).
        Four scenarios are built-in: clean, nulls, outliers, mixed.
    """

    FAULT_SCENARIOS: dict[str, dict | None] = {
        "clean": None,
        "nulls": {
            "nulls": {"fare_amount": 0.10},
        },
        "outliers": {
            "outliers": [{"column": "trip_distance", "value": 999.0, "rate": 0.08}],
        },
        "mixed": {
            "nulls":    {"fare_amount": 0.05},
            "outliers": [{"column": "trip_distance", "value": 999.0, "rate": 0.05}],
        },
    }

    def __init__(
        self,
        base_df:  pd.DataFrame,
        profile:  dict,
        rng_seed: int = 42,
    ) -> None:
        """
        Args:
            base_df:  Clean reference DataFrame.  Batches are sampled from this.
            profile:  Baseline profile dict (null thresholds, value ranges, schema).
            rng_seed: Seed for reproducible batch sampling and fault injection.
        """
        self._base_df  = base_df.reset_index(drop=True)
        self._profile  = profile
        self._rng      = np.random.default_rng(rng_seed)
        # Each injection call uses a unique seed derived from the master RNG
        self._inj_seed = int(self._rng.integers(0, 100_000))

    # ─────────────────────────────────────────────────────────────
    # Private helpers
    # ─────────────────────────────────────────────────────────────

    def _sample_batch(self, batch_size: int) -> pd.DataFrame:
        """
        Sample `batch_size` rows from base_df with replacement.

        Returns a freshly indexed DataFrame.
        """
        idx = self._rng.integers(0, len(self._base_df), size=batch_size)
        return self._base_df.iloc[idx].reset_index(drop=True)

    def _pick_scenario(self, fault_rate: float) -> str:
        """
        Randomly select a scenario name.

        With probability (1 - fault_rate) returns 'clean'.
        Otherwise picks uniformly from the non-clean scenarios.
        """
        if self._rng.random() >= fault_rate:
            return "clean"
        fault_names = [k for k in self.FAULT_SCENARIOS if k != "clean"]
        return fault_names[int(self._rng.integers(0, len(fault_names)))]

    def _inject(
        self,
        df:            pd.DataFrame,
        scenario_name: str,
        batch_id:      str,
    ) -> tuple[pd.DataFrame, dict]:
        """
        Apply fault injection for the given scenario.

        Args:
            df:            Clean sampled batch.
            scenario_name: Key from FAULT_SCENARIOS.
            batch_id:      Identifier embedded in the manifest.

        Returns:
            (broken_df, manifest) — manifest has an empty injections list for
            the 'clean' scenario.
        """
        config = self.FAULT_SCENARIOS.get(scenario_name)
        if config is None:
            manifest: dict[str, Any] = {
                "batch_id":        batch_id,
                "source_rows":     len(df),
                "injections":      [],
                "injection_types": [],
            }
            return df.copy(), manifest

        inj = BugInjector(seed=self._inj_seed)
        self._inj_seed += 1
        return inj.inject_all(df, config, batch_id=batch_id)

    # ─────────────────────────────────────────────────────────────
    # Public API
    # ─────────────────────────────────────────────────────────────

    def run(
        self,
        n_batches:  int   = 10,
        batch_size: int   = 200,
        fault_rate: float = 0.6,
    ) -> list[dict]:
        """
        Run `n_batches` through the self-healing pipeline and return results.

        Each batch is:
          1. Sampled from base_df
          2. Optionally fault-injected (based on fault_rate)
          3. Processed by the 5-node iterative LangGraph pipeline

        Args:
            n_batches:  Number of batches to process.
            batch_size: Rows per batch.
            fault_rate: Probability [0, 1] that any given batch has faults.

        Returns:
            List of per-batch result dicts, each containing:
              batch_id, scenario, batch_size, passes, applied, advisory,
              latency_s, error, manifest, state
        """
        # Lazy import to avoid circular deps and slow startup
        from src.evaluation.agent_evaluator import run_agent_iterative

        results: list[dict] = []

        for i in range(n_batches):
            batch_id  = f"stream_{i:04d}"
            scenario  = self._pick_scenario(fault_rate)
            df        = self._sample_batch(batch_size)
            broken_df, manifest = self._inject(df, scenario, batch_id)

            t0    = time.perf_counter()
            state = run_agent_iterative(broken_df, self._profile, batch_id=batch_id)
            latency = round(time.perf_counter() - t0, 4)

            fr_sum = (state.get("fixer_report") or {}).get("summary", {})

            results.append({
                "batch_id":   batch_id,
                "scenario":   scenario,
                "batch_size": batch_size,
                "passes":     state.get("pass_number", 1) - 1,
                "applied":    fr_sum.get("applied",  0),
                "advisory":   fr_sum.get("advisory", 0),
                "error":      state.get("error"),
                "latency_s":  latency,
                "manifest":   manifest,
                "state":      state,
            })

        return results

    # ─────────────────────────────────────────────────────────────
    # Aggregation
    # ─────────────────────────────────────────────────────────────

    @staticmethod
    def summary(results: list[dict]) -> dict:
        """
        Aggregate a list of per-batch results into a stream-level summary.

        Args:
            results: Return value of run().

        Returns:
            {
              total_batches:   int,
              clean_batches:   int,
              faulted_batches: int,
              error_batches:   int,
              multi_pass:      int,   # batches that needed > 1 pass
              avg_passes:      float,
              total_applied:   int,
              avg_latency_s:   float,
              all_converged:   bool,  # True iff every batch ended with applied==0
            }
        """
        n = len(results)
        if n == 0:
            return {
                "total_batches": 0, "clean_batches": 0, "faulted_batches": 0,
                "error_batches": 0, "multi_pass": 0, "avg_passes": 0.0,
                "total_applied": 0, "avg_latency_s": 0.0, "all_converged": True,
            }

        faulted    = [r for r in results if r["scenario"] != "clean"]
        errors     = [r for r in results if r["error"]]
        multi_pass = [r for r in results if r["passes"] > 1]

        return {
            "total_batches":   n,
            "clean_batches":   n - len(faulted),
            "faulted_batches": len(faulted),
            "error_batches":   len(errors),
            "multi_pass":      len(multi_pass),
            "avg_passes":      round(sum(r["passes"] for r in results) / n, 2),
            "total_applied":   sum(r["applied"] for r in results),
            "avg_latency_s":   round(sum(r["latency_s"] for r in results) / n, 4),
            "all_converged":   all(r["applied"] == 0 for r in results),
        }
