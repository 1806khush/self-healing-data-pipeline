"""
src/simulation/controlled_stream.py

Controlled Stream Simulator — Day 25.

Scripted variant of StreamSimulator: the fault schedule is explicit —
you specify exactly which batch gets which fault, in what order.
No randomness in scenario selection (RNG is still used for batch sampling
and per-batch injection, so results are reproducible via rng_seed).

Extended FAULT_SCENARIOS beyond StreamSimulator:
  heavy_nulls  — 20 % nulls in fare_amount + 15 % in tip_amount
  type_errors  — 12 % of trip_distance rows replaced with dollar strings
  schema_drift — rename fare_amount → fare_amt
  worst_case   — nulls + outliers + schema rename combined

Usage
─────
    from src.simulation.controlled_stream import ControlledStreamSimulator

    schedule = [
        "clean", "clean",
        "nulls",           # ← first injected fault
        "outliers",
        "clean",
        "mixed",           # ← compound fault
        "clean",
        "heavy_nulls",
        "clean",
        "type_errors",
        "clean",
        "worst_case",
    ]

    sim     = ControlledStreamSimulator(clean_df, profile, schedule, rng_seed=25)
    results = sim.run_live(batch_size=200)
    report  = ControlledStreamSimulator.summary(results)

Result dict (one entry per batch)
──────────────────────────────────
{
    batch_id         : str,
    batch_index      : int,       # position in schedule (0-based)
    scenario         : str,       # scenario name or "custom"
    batch_size       : int,
    issues_before    : int,       # issues on raw broken batch (pre-healing)
    issues_after     : int,       # issues on healed_df (post-healing)
    health_before    : float,     # 1.0 - min(1, issues_before / 10)
    health_after     : float,     # 1.0 - min(1, issues_after  / 10)
    passes           : int,       # total pipeline passes to convergence
    applied          : int,       # total fixes applied across all passes
    advisory         : int,
    latency_s        : float,
    error            : str | None,
    manifest         : dict,
    state            : dict,      # full final PipelineState
}
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd

from src.detection import monitor as _monitor
from src.utils.injector import BugInjector


# ─────────────────────────────────────────────────────────────
# Extended fault scenario catalogue
# ─────────────────────────────────────────────────────────────

FAULT_SCENARIOS: dict[str, dict | None] = {
    # ── Inherited from StreamSimulator ───────────────────────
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

    # ── New for Day 25 ────────────────────────────────────────
    "heavy_nulls": {
        "nulls": {
            "fare_amount": 0.20,
            "tip_amount":  0.15,
        },
    },
    "type_errors": {
        "type_errors":     {"trip_distance": "dollar"},
        "type_error_rate": 0.12,
    },
    "schema_drift": {
        "schema_drift": {"rename": {"fare_amount": "fare_amt"}},
    },
    "worst_case": {
        "nulls":    {"fare_amount": 0.15},
        "outliers": [{"column": "trip_distance", "value": 999.0, "rate": 0.08}],
        "schema_drift": {"rename": {"tip_amount": "tip_amt"}},
    },
}


# ─────────────────────────────────────────────────────────────
# Health scoring helper
# ─────────────────────────────────────────────────────────────

def _health_score(issues: int, scale: int = 10) -> float:
    """
    Convert an issue count to a [0, 1] health score.

    health = 1.0 when issues == 0 (fully healthy).
    health = 0.0 when issues >= scale (completely unhealthy).
    Linear interpolation in between.

    Args:
        issues: Number of issues detected.
        scale:  Issue count that maps to health 0.0 (default 10).

    Returns:
        float in [0.0, 1.0].
    """
    return round(max(0.0, 1.0 - issues / scale), 4)


# ─────────────────────────────────────────────────────────────
# ControlledStreamSimulator
# ─────────────────────────────────────────────────────────────

class ControlledStreamSimulator:
    """
    Simulates a live data stream with an explicit, scripted fault schedule.

    Unlike StreamSimulator (which randomly selects faults by fault_rate),
    every batch's fault type is pre-specified so you can demonstrate exact
    break-and-heal sequences for demos and stress tests.

    Parameters
    ----------
    base_df   : Clean reference DataFrame. Batches are sampled from this.
    profile   : Baseline profile dict (thresholds, value ranges, schema).
    schedule  : Ordered list of scenario names (str) or custom fault config
                dicts.  str entries must be keys in FAULT_SCENARIOS.
    rng_seed  : Seed for reproducible batch sampling and fault injection.
    """

    def __init__(
        self,
        base_df:  pd.DataFrame,
        profile:  dict,
        schedule: list[str | dict],
        rng_seed: int = 25,
    ) -> None:
        if not schedule:
            raise ValueError("schedule must contain at least one entry")

        self._base_df  = base_df.reset_index(drop=True)
        self._profile  = profile
        self._schedule = schedule
        self._rng      = np.random.default_rng(rng_seed)
        self._inj_seed = int(self._rng.integers(0, 100_000))

    # ─────────────────────────────────────────────────────────
    # Private helpers
    # ─────────────────────────────────────────────────────────

    def _sample_batch(self, batch_size: int) -> pd.DataFrame:
        """Sample batch_size rows from base_df.

        Uses without-replacement sampling when batch_size <= len(base_df) so
        that structurally clean batches contain no duplicate rows and will not
        trip the duplicate detector.  Falls back to with-replacement when the
        requested batch is larger than the base dataset.
        """
        n = len(self._base_df)
        replace = batch_size > n
        idx = self._rng.choice(n, size=batch_size, replace=replace)
        return self._base_df.iloc[idx].reset_index(drop=True)

    def _resolve_entry(self, entry: str | dict) -> tuple[str, dict | None]:
        """
        Resolve a schedule entry to (scenario_name, fault_config).

        str entries are looked up in FAULT_SCENARIOS.
        dict entries are used directly as fault_config with name "custom".
        """
        if isinstance(entry, str):
            if entry not in FAULT_SCENARIOS:
                raise ValueError(
                    f"Unknown scenario '{entry}'. "
                    f"Available: {sorted(FAULT_SCENARIOS)}"
                )
            return entry, FAULT_SCENARIOS[entry]
        # dict → custom config
        return "custom", entry

    def _inject(
        self,
        df:          pd.DataFrame,
        config:      dict | None,
        scenario:    str,
        batch_id:    str,
    ) -> tuple[pd.DataFrame, dict]:
        """Apply BugInjector.inject_all() or return clean batch."""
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

    @staticmethod
    def _issues_on(df: pd.DataFrame, profile: dict, batch_id: str) -> int:
        """Run a quick monitor pass and return actionable issue count.

        Excludes advisory-only ``statistical_outlier`` issues (IQR-based,
        severity='low') because these do not represent business-rule
        violations — the outlier detector marks them as advisory and the
        batch still passes overall.  Only hard violations (range, null,
        type, schema, duplicate) are counted.
        """
        try:
            report = _monitor.run(df, profile, batch_id=batch_id)
            hard_issues = [
                iss for iss in report.get("all_issues", [])
                if iss.get("issue_type") != "statistical_outlier"
            ]
            return len(hard_issues)
        except Exception:
            return -1  # sentinel: monitor errored

    # ─────────────────────────────────────────────────────────
    # Public API — schedule preview
    # ─────────────────────────────────────────────────────────

    def schedule_summary(self) -> str:
        """
        Return a human-readable preview of the fault schedule.

        Example output:
            Batch schedule  (12 entries)
            ─────────────────────────────────
            [00]  clean
            [01]  clean
            [02]  nulls          ← FAULT
            [03]  outliers       ← FAULT
            ...
        """
        lines = [
            f"Batch schedule  ({len(self._schedule)} entries)",
            "─" * 42,
        ]
        for i, entry in enumerate(self._schedule):
            if isinstance(entry, str):
                is_fault = entry != "clean"
                tag = "  ← FAULT" if is_fault else ""
                lines.append(f"  [{i:02d}]  {entry}{tag}")
            else:
                lines.append(f"  [{i:02d}]  custom config  ← FAULT")
        return "\n".join(lines)

    # ─────────────────────────────────────────────────────────
    # Public API — run
    # ─────────────────────────────────────────────────────────

    def run_live(
        self,
        batch_size: int  = 200,
        verbose:    bool = True,
        prefix:     str  = "stream",
    ) -> list[dict]:
        """
        Process every batch in the schedule and return per-batch results.

        Each batch is:
          1. Sampled from base_df (with replacement)
          2. Fault-injected per the schedule entry
          3. Pre-healing issue count measured (quick monitor pass)
          4. Fed through the 5-node iterative agent pipeline
          5. Post-healing issue count measured from the final state

        Args:
            batch_size : Rows per batch.
            verbose    : Print real-time output as each batch runs.
            prefix     : Batch ID prefix (e.g., "stream" → "stream_0002").

        Returns:
            List of per-batch result dicts.
        """
        from src.evaluation.agent_evaluator import run_agent_iterative

        if verbose:
            _print_header(len(self._schedule))

        results: list[dict] = []

        for i, entry in enumerate(self._schedule):
            batch_id          = f"{prefix}_{i:04d}"
            scenario, config  = self._resolve_entry(entry)

            df        = self._sample_batch(batch_size)
            broken_df, manifest = self._inject(df, config, scenario, batch_id)

            # ── Pre-healing issue count ───────────────────────
            issues_before = self._issues_on(broken_df, self._profile, batch_id)

            # ── Run agent pipeline ────────────────────────────
            t0    = time.perf_counter()
            state = run_agent_iterative(broken_df, self._profile, batch_id=batch_id)
            latency = round(time.perf_counter() - t0, 4)

            # ── Post-healing issue count ──────────────────────
            _healed       = state.get("healed_df")
            healed_df     = _healed if _healed is not None else broken_df
            issues_after  = self._issues_on(healed_df, self._profile, batch_id + "_healed")

            fr_sum = (state.get("fixer_report") or {}).get("summary", {})
            passes  = state.get("pass_number", 1) - 1
            applied = fr_sum.get("applied",  0)
            advisory= fr_sum.get("advisory", 0)
            error   = state.get("error")

            result: dict[str, Any] = {
                "batch_id":      batch_id,
                "batch_index":   i,
                "scenario":      scenario,
                "batch_size":    batch_size,
                "issues_before": issues_before,
                "issues_after":  issues_after,
                "health_before": _health_score(max(0, issues_before)),
                "health_after":  _health_score(max(0, issues_after)),
                "passes":        passes,
                "applied":       applied,
                "advisory":      advisory,
                "latency_s":     latency,
                "error":         error,
                "manifest":      manifest,
                "state":         state,
            }
            results.append(result)

            if verbose:
                _print_batch_result(result)

        if verbose:
            _print_footer(results)

        return results

    # ─────────────────────────────────────────────────────────
    # Aggregation (mirrors StreamSimulator.summary interface)
    # ─────────────────────────────────────────────────────────

    @staticmethod
    def summary(results: list[dict]) -> dict:
        """
        Aggregate per-batch results into a stream-level summary.

        Args:
            results: Return value of run_live().

        Returns:
            {
              total_batches    : int,
              clean_batches    : int,
              faulted_batches  : int,
              error_batches    : int,
              multi_pass       : int,     # batches that needed > 1 pass
              avg_passes       : float,
              total_applied    : int,
              avg_latency_s    : float,
              all_converged    : bool,    # True iff every batch has issues_after == 0
              avg_health_before: float,
              avg_health_after : float,
              healing_delta    : float,   # avg_health_after - avg_health_before
            }
        """
        n = len(results)
        if n == 0:
            return {
                "total_batches": 0, "clean_batches": 0, "faulted_batches": 0,
                "error_batches": 0, "multi_pass": 0, "avg_passes": 0.0,
                "total_applied": 0, "avg_latency_s": 0.0, "all_converged": True,
                "avg_health_before": 1.0, "avg_health_after": 1.0, "healing_delta": 0.0,
            }

        faulted    = [r for r in results if r["scenario"] not in ("clean",)]
        errors     = [r for r in results if r["error"]]
        multi_pass = [r for r in results if r["passes"] > 1]

        avg_hb = round(sum(r["health_before"] for r in results) / n, 4)
        avg_ha = round(sum(r["health_after"]  for r in results) / n, 4)

        return {
            "total_batches":     n,
            "clean_batches":     n - len(faulted),
            "faulted_batches":   len(faulted),
            "error_batches":     len(errors),
            "multi_pass":        len(multi_pass),
            "avg_passes":        round(sum(r["passes"] for r in results) / n, 2),
            "total_applied":     sum(r["applied"] for r in results),
            "avg_latency_s":     round(sum(r["latency_s"] for r in results) / n, 4),
            "all_converged":     all(r["issues_after"] == 0 for r in results),
            "avg_health_before": avg_hb,
            "avg_health_after":  avg_ha,
            "healing_delta":     round(avg_ha - avg_hb, 4),
        }


# ─────────────────────────────────────────────────────────────
# Terminal output helpers (used by run_live)
# ─────────────────────────────────────────────────────────────

_WIDTH = 62


def _print_header(n: int) -> None:
    print("╔" + "═" * (_WIDTH - 2) + "╗")
    title = f"  Live Stream  │  {n} batches  │  scripted fault schedule  "
    print("║" + title.ljust(_WIDTH - 2) + "║")
    print("╚" + "═" * (_WIDTH - 2) + "╝")
    print()


def _print_batch_result(r: dict) -> None:
    bid      = r["batch_id"]
    scenario = r["scenario"]
    passes   = r["passes"]
    latency  = r["latency_s"]
    applied  = r["applied"]
    ib       = r["issues_before"]
    ia       = r["issues_after"]

    is_fault = scenario not in ("clean",)

    if r["error"]:
        print(f"  [{bid}]  {scenario:<14}  ❌ ERROR: {r['error']}")
        return

    if not is_fault:
        # Clean batch
        print(
            f"  [{bid}]  {'clean':<14}  "
            f"✅ CLEAN  —  0 issues  │  {passes} pass  │  {latency:.3f}s"
        )
    else:
        # Faulted batch
        heal_icon = "✅ HEALED" if ia == 0 else "⚠️  PARTIAL"
        print(
            f"  [{bid}]  {scenario:<14}  "
            f"⚡ FAULT  →  {ib} issue{'s' if ib != 1 else ''} detected"
        )
        print(
            f"  {' ' * len(bid)}   {' ' * 14}  "
            f"{heal_icon}  {applied} fix{'es' if applied != 1 else ''} applied  │  "
            f"{passes} pass{'es' if passes != 1 else ''}  │  {latency:.3f}s"
        )


def _print_footer(results: list[dict]) -> None:
    report = ControlledStreamSimulator.summary(results)
    print()
    print('─' * _WIDTH)
    print(f"  Total batches    : {report['total_batches']}")
    print(f"  Clean batches    : {report['clean_batches']}")
    print(f"  Faulted batches  : {report['faulted_batches']}")
    print(f"  Errors           : {report['error_batches']}")
    print(f"  Multi-pass       : {report['multi_pass']}")
    print(f"  Total fixes      : {report['total_applied']}")
    print(f"  Avg latency (s)  : {report['avg_latency_s']}")
    print(f"  Avg health before: {report['avg_health_before']:.2%}")
    print(f"  Avg health after : {report['avg_health_after']:.2%}")
    print(f"  All converged?   : {report['all_converged']}")
    print('─' * _WIDTH)
