"""
src/stress/stress_tester.py

End-to-End Stress Tester — Day 26.

Runs the full Self-Healing Pipeline Agent over a long, mixed-size batch
stream and measures:
  • Memory growth per batch (tracemalloc)
  • Latency per batch
  • Crash resilience — exceptions are caught per batch, never crash the run
  • Stuck-state detection — batches that exceed timeout_s are flagged
  • Audit-log completeness — writes JSONL audit records for every batch

Architecture
────────────
StressTester does NOT reuse ControlledStreamSimulator.  Instead it owns a
tighter batch loop so it can interleave memory snapshots, timeouts, and
audit writes at the right places.

Usage
─────
    from src.stress.stress_tester import StressTester

    tester = StressTester(
        clean_df    = df,
        profile     = profile,
        n_batches   = 50,
        batch_sizes = [50, 100, 200, 500],   # cycled
        fault_mix   = None,                   # auto-generated schedule
        log_dir     = "logs/stress",
        rng_seed    = 26,
        timeout_s   = 60.0,
    )
    results = tester.run()
    report  = StressTester.summary(results)
    StressTester.print_report(results)

Result dict (one entry per batch)
──────────────────────────────────
{
    "batch_id"         : str,
    "batch_index"      : int,
    "scenario"         : str,
    "batch_size"       : int,
    "issues_before"    : int,    # hard violations on broken batch
    "issues_after"     : int,    # hard violations on healed batch
    "health_before"    : float,
    "health_after"     : float,
    "passed"           : bool,   # overall_passed on healed batch
    "passes"           : int,    # pipeline convergence passes
    "applied"          : int,    # total fixes applied (all passes)
    "advisory"         : int,
    "latency_s"        : float,
    "memory_mb_before" : float,  # tracemalloc current before batch
    "memory_mb_after"  : float,  # tracemalloc current after batch
    "memory_delta_mb"  : float,  # after - before
    "peak_memory_mb"   : float,  # tracemalloc peak during batch
    "timed_out"        : bool,   # True if latency_s > timeout_s
    "audit_written"    : bool,   # True if audit log write succeeded
    "error"            : str | None,
    "manifest"         : dict,
    "state"            : dict,   # full final PipelineState
}
"""

from __future__ import annotations

import time
import tracemalloc
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.detection import monitor as _monitor
from src.utils.injector import BugInjector
from src.utils.audit_logger import AuditLogger


# ─────────────────────────────────────────────────────────────
# Fault catalogue — superset of ControlledStreamSimulator
# ─────────────────────────────────────────────────────────────

FAULT_SCENARIOS: dict[str, dict | None] = {
    "clean":       None,
    "nulls":       {"nulls": {"fare_amount": 0.10}},
    "outliers":    {"outliers": [{"column": "trip_distance", "value": 999.0, "rate": 0.08}]},
    "mixed":       {
        "nulls":    {"fare_amount": 0.10},
        "outliers": [{"column": "trip_distance", "value": 999.0, "rate": 0.05}],
    },
    "heavy_nulls": {
        "nulls": {"fare_amount": 0.20, "tip_amount": 0.15},
    },
    "type_errors": {
        "type_errors":     {"trip_distance": "dollar"},
        "type_error_rate": 0.12,
    },
    "schema_drift": {
        "schema_drift": {"rename": {"fare_amount": "fare_amt"}},
    },
    "worst_case": {
        "nulls":       {"fare_amount": 0.15},
        "outliers":    [{"column": "trip_distance", "value": 999.0, "rate": 0.08}],
        "schema_drift": {"rename": {"tip_amount": "tip_amt"}},
    },
}

# Faulted scenario names (excluding "clean")
_FAULT_NAMES = [k for k in FAULT_SCENARIOS if k != "clean"]

# Width for the text display
_WIDTH = 68


# ─────────────────────────────────────────────────────────────
# Helper: build pipeline_report dict from agent state
# ─────────────────────────────────────────────────────────────

def _pipeline_report_from_state(state: dict, source_rows: int, healed_rows: int) -> dict:
    """Assemble a pipeline_report dict compatible with AuditLogger.log_run()."""
    mr  = state.get("monitor_report") or {}
    fr  = state.get("fixer_report")  or {}
    fs  = fr.get("summary", {})
    iss = mr.get("issue_summary", {})
    return {
        "batch_id":       state.get("batch_id"),
        "timestamp":      mr.get("timestamp"),
        "source_rows":    source_rows,
        "healed_rows":    healed_rows,
        "overall_passed": mr.get("overall_passed", True),
        "halted":         fr.get("halted", False),
        "summary": {
            "issues_detected": iss.get("total", 0),
            "fixes_applied":   fs.get("applied",           0),
            "fixes_held":      fs.get("skipped_approval",  0),
            "advisories":      fs.get("advisory",          0),
            "fixes_failed":    fs.get("failed",            0),
            "rows_dropped":    0,
        },
    }


def _issues_hard(df: pd.DataFrame, profile: dict, batch_id: str) -> int:
    """Count hard (non-advisory) issues on df — same logic as ControlledStreamSimulator."""
    try:
        report = _monitor.run(df, profile, batch_id=batch_id)
        hard = [
            iss for iss in report.get("all_issues", [])
            if iss.get("issue_type") != "statistical_outlier"
        ]
        return len(hard)
    except Exception:
        return -1


# ─────────────────────────────────────────────────────────────
# StressTester
# ─────────────────────────────────────────────────────────────

class StressTester:
    """
    End-to-end stress test runner for the Self-Healing Pipeline Agent.

    Args:
        clean_df    : Base clean DataFrame (rows are sampled from this).
        profile     : Column-level validation profile dict.
        n_batches   : Total number of batches to process (default 50).
        batch_sizes : List of batch sizes to cycle through.
                      Default: [50, 100, 200, 500].
        fault_mix   : Optional explicit list of scenario names (length must
                      equal n_batches).  If None, a schedule is auto-generated
                      with ~30% clean and the rest evenly distributed across
                      fault scenarios.
        log_dir     : Directory for the JSONL audit log.  Created if absent.
        log_filename: Name for the audit log file.
        rng_seed    : Seed for reproducible sampling and injection.
        timeout_s   : Wall-clock threshold (seconds) above which a batch is
                      flagged as timed_out.  Does NOT interrupt execution.
        allow_approval_override : Passed through to the agent pipeline.
        verbose     : If True, print per-batch progress.
    """

    def __init__(
        self,
        clean_df:                pd.DataFrame,
        profile:                 dict,
        n_batches:               int                 = 50,
        batch_sizes:             list[int]    | None = None,
        fault_mix:               list[str]    | None = None,
        log_dir:                 str | Path          = "logs/stress",
        log_filename:            str                 = "stress_audit.jsonl",
        rng_seed:                int                 = 26,
        timeout_s:               float               = 60.0,
        allow_approval_override: bool                = True,
        verbose:                 bool                = True,
    ) -> None:
        self._clean_df   = clean_df.reset_index(drop=True)
        self._profile    = profile
        self._n_batches  = n_batches
        self._batch_sizes = batch_sizes if batch_sizes is not None else [50, 100, 200, 500]
        self._fault_mix  = fault_mix
        self._log_dir    = Path(log_dir)
        self._log_filename = log_filename
        self._rng        = np.random.default_rng(rng_seed)
        self._timeout_s  = timeout_s
        self._override   = allow_approval_override
        self._verbose    = verbose
        self._injector   = BugInjector(seed=rng_seed)

        # Build schedule if not provided
        if self._fault_mix is None:
            self._fault_mix = self._build_schedule(n_batches, rng_seed)

        if len(self._fault_mix) != n_batches:
            raise ValueError(
                f"fault_mix length ({len(self._fault_mix)}) must equal "
                f"n_batches ({n_batches})"
            )

    # ── Schedule builder ─────────────────────────────────────

    @staticmethod
    def _build_schedule(n: int, seed: int) -> list[str]:
        """
        Auto-generate a fault schedule with ~30% clean batches.
        Fault types are shuffled and tiled so every type appears proportionally.
        """
        rng = np.random.default_rng(seed)
        schedule: list[str] = []
        all_names = list(FAULT_SCENARIOS.keys())   # includes "clean"

        for i in range(n):
            # 30% chance of clean, otherwise pick from faulted scenarios
            if rng.random() < 0.30:
                schedule.append("clean")
            else:
                schedule.append(_FAULT_NAMES[int(rng.integers(0, len(_FAULT_NAMES)))])

        return schedule

    # ── Batch sampler ────────────────────────────────────────

    def _sample_batch(self, batch_size: int) -> pd.DataFrame:
        """Sample batch_size rows from clean_df (without replacement when possible)."""
        n = len(self._clean_df)
        replace = batch_size > n
        idx = self._rng.choice(n, size=batch_size, replace=replace)
        return self._clean_df.iloc[idx].reset_index(drop=True)

    # ── Single batch runner ──────────────────────────────────

    def _run_batch(
        self,
        batch_index: int,
        scenario:    str,
        batch_size:  int,
    ) -> dict:
        """
        Run one batch through the pipeline.  Always returns a result dict —
        exceptions are caught and stored in result["error"].
        """
        from src.evaluation.agent_evaluator import run_agent_iterative

        batch_id = f"stress_b{batch_index:03d}"

        # ── memory snapshot before ───────────────────────────
        tracemalloc.reset_peak()
        mem_before, _ = tracemalloc.get_traced_memory()

        t0 = time.perf_counter()
        error: str | None = None
        state: dict = {}
        manifest: dict = {}
        healed_df: pd.DataFrame | None = None
        audit_written = False

        try:
            # 1. Sample clean batch
            batch_df = self._sample_batch(batch_size)
            source_rows = len(batch_df)

            # 2. Inject faults (or leave clean)
            config = FAULT_SCENARIOS[scenario]
            if config is None:
                broken_df = batch_df.copy()
            else:
                broken_df, manifest = self._injector.inject_all(
                    batch_df, config, batch_id=batch_id
                )

            # 3. Count issues BEFORE healing
            issues_before = _issues_hard(broken_df, self._profile, batch_id + "_pre")

            # 4. Run agent iterative pipeline
            state = run_agent_iterative(
                broken_df,
                self._profile,
                batch_id=batch_id,
                allow_override=self._override,
            )

            # 5. Extract healed DataFrame
            _h = state.get("healed_df")
            healed_df = _h if _h is not None else broken_df
            healed_rows = len(healed_df)

            # 6. Count issues AFTER healing
            issues_after = _issues_hard(healed_df, self._profile, batch_id + "_post")

            # 7. Extract convergence stats
            fr_sum  = (state.get("fixer_report") or {}).get("summary", {})
            passes  = state.get("pass_number", 1) - 1
            applied = fr_sum.get("applied",  0)
            advisory= fr_sum.get("advisory", 0)
            mr      = state.get("monitor_report") or {}
            passed  = mr.get("overall_passed", issues_after == 0)

            # 8. Write audit log
            try:
                logger = AuditLogger(
                    log_dir=self._log_dir, filename=self._log_filename
                )
                pr = _pipeline_report_from_state(state, source_rows, healed_rows)
                dr = state.get("diagnosis_report") or {"batch_id": batch_id, "diagnoses": []}
                fr = state.get("fixer_report")     or {"batch_id": batch_id, "repairs":   []}
                logger.log_run(pr)
                logger.log_diagnoses(dr)
                logger.log_repairs(fr)
                audit_written = True
            except Exception as ae:
                error = (error or "") + f" | audit_err: {ae}"

        except Exception as exc:
            error = repr(exc)
            issues_before = issues_after = -1
            passed  = False
            passes  = 0
            applied = advisory = 0
            source_rows = healed_rows = 0

        # ── timing + memory snapshot after ───────────────────
        latency_s = time.perf_counter() - t0
        mem_after, mem_peak = tracemalloc.get_traced_memory()

        # Clamp issues to 0 before computing health so -1 (error sentinel)
        # gives health=1.0 rather than health=1.1
        health_before = max(0.0, 1.0 - min(1.0, max(0, issues_before) / 10))
        health_after  = max(0.0, 1.0 - min(1.0, max(0, issues_after)  / 10))
        mem_delta_mb  = (mem_after - mem_before) / 1e6

        return {
            "batch_id":          batch_id,
            "batch_index":       batch_index,
            "scenario":          scenario,
            "batch_size":        batch_size,
            "issues_before":     issues_before,
            "issues_after":      issues_after,
            "health_before":     health_before,
            "health_after":      health_after,
            "passed":            passed,
            "passes":            passes,
            "applied":           applied,
            "advisory":          advisory,
            "latency_s":         round(latency_s, 4),
            "memory_mb_before":  round(mem_before  / 1e6, 3),
            "memory_mb_after":   round(mem_after   / 1e6, 3),
            "memory_delta_mb":   round(mem_delta_mb,       3),
            "peak_memory_mb":    round(mem_peak    / 1e6, 3),
            "timed_out":         latency_s > self._timeout_s,
            "audit_written":     audit_written,
            "error":             error,
            "manifest":          manifest,
            "state":             state,
        }


    # ── Main run loop ────────────────────────────────────────

    def run(self) -> list[dict]:
        """
        Execute the full stress test.

        Returns:
            List of per-batch result dicts (length == n_batches).
        """
        # Start tracemalloc for the entire run
        if not tracemalloc.is_tracing():
            tracemalloc.start()

        self._log_dir.mkdir(parents=True, exist_ok=True)

        # Always start with a clean log so re-runs don't accumulate duplicates
        log_path = self._log_dir / self._log_filename
        if log_path.exists():
            log_path.write_text("")  # truncate (unlink blocked on Windows mounts)

        if self._verbose:
            print("=" * _WIDTH)
            print(f"  Stress Test  —  {self._n_batches} batches")
            print(f"  Fault schedule: auto-generated" if True else "")
            print(f"  Batch sizes   : {self._batch_sizes}")
            print(f"  Audit log     : {self._log_dir / self._log_filename}")
            print("=" * _WIDTH)

        results: list[dict] = []
        n_sizes = len(self._batch_sizes)

        for i in range(self._n_batches):
            scenario   = self._fault_mix[i]
            batch_size = self._batch_sizes[i % n_sizes]

            result = self._run_batch(i, scenario, batch_size)
            results.append(result)

            if self._verbose:
                _print_batch_line(result)

        if self._verbose:
            _print_footer(results)

        return results

    # ── Static analysis helpers ──────────────────────────────

    @staticmethod
    def summary(results: list[dict]) -> dict:
        """
        Aggregate statistics across all batch results.

        Returns dict with keys:
            total_batches, clean_batches, faulted_batches, error_batches,
            timed_out_batches, multi_pass, total_applied, audit_failures,
            avg_latency_s, p95_latency_s, max_latency_s,
            avg_health_before, avg_health_after,
            avg_memory_delta_mb, peak_memory_mb, total_memory_delta_mb,
            all_converged
        """
        if not results:
            return {}

        clean_count    = sum(1 for r in results if r["scenario"] == "clean")
        faulted_count  = sum(1 for r in results if r["scenario"] != "clean")
        error_count    = sum(1 for r in results if r["error"] is not None)
        timeout_count  = sum(1 for r in results if r["timed_out"])
        multi_pass     = sum(1 for r in results if r["passes"] > 1)
        total_applied  = sum(r["applied"] for r in results)
        audit_failures = sum(1 for r in results if not r["audit_written"])

        latencies = [r["latency_s"] for r in results]
        sorted_lat = sorted(latencies)
        p95_idx    = int(len(sorted_lat) * 0.95)
        p95_lat    = sorted_lat[min(p95_idx, len(sorted_lat) - 1)]

        hb = [r["health_before"] for r in results if r["issues_before"] >= 0]
        ha = [r["health_after"]  for r in results if r["issues_after"]  >= 0]

        deltas = [r["memory_delta_mb"] for r in results]
        peaks  = [r["peak_memory_mb"]  for r in results]

        all_converged = all(
            r["issues_after"] == 0
            for r in results
            if r["error"] is None and r["scenario"] != "clean"
        )

        return {
            "total_batches":       len(results),
            "clean_batches":       clean_count,
            "faulted_batches":     faulted_count,
            "error_batches":       error_count,
            "timed_out_batches":   timeout_count,
            "multi_pass":          multi_pass,
            "total_applied":       total_applied,
            "audit_failures":      audit_failures,
            "avg_latency_s":       round(sum(latencies) / len(latencies), 4),
            "p95_latency_s":       round(p95_lat, 4),
            "max_latency_s":       round(max(latencies), 4),
            "avg_health_before":   round(sum(hb) / len(hb), 4) if hb else 1.0,
            "avg_health_after":    round(sum(ha) / len(ha), 4) if ha else 1.0,
            "avg_memory_delta_mb": round(sum(deltas) / len(deltas), 3),
            "peak_memory_mb":      round(max(peaks),            3),
            "total_memory_delta_mb": round(sum(deltas),         3),
            "all_converged":       all_converged,
        }


# ─────────────────────────────────────────────────────────────
# Display helpers
# ─────────────────────────────────────────────────────────────

def _print_batch_line(r: dict) -> None:
    status = "ERR" if r["error"] else ("TO" if r["timed_out"] else "OK ")
    hb = r["health_before"]
    ha = r["health_after"]
    mem = r["memory_delta_mb"]
    sign = "+" if mem >= 0 else ""
    print(
        f"  [{r['batch_index']:03d}] {r['scenario']:<12s}  sz={r['batch_size']:>4d}"
        f"  health {hb:.0%}->{ha:.0%}"
        f"  {r['latency_s']:.2f}s"
        f"  mem{sign}{mem:.2f}MB"
        f"  {status}"
    )


def _print_footer(results: list[dict]) -> None:
    rpt = StressTester.summary(results)
    print()
    print("-" * _WIDTH)
    print(f"  Total batches      : {rpt['total_batches']}")
    print(f"  Clean batches      : {rpt['clean_batches']}")
    print(f"  Faulted batches    : {rpt['faulted_batches']}")
    print(f"  Errors             : {rpt['error_batches']}")
    print(f"  Timed out          : {rpt['timed_out_batches']}")
    print(f"  Multi-pass         : {rpt['multi_pass']}")
    print(f"  Total fixes        : {rpt['total_applied']}")
    print(f"  Audit failures     : {rpt['audit_failures']}")
    print(f"  Avg latency (s)    : {rpt['avg_latency_s']}")
    print(f"  p95 latency (s)    : {rpt['p95_latency_s']}")
    print(f"  Max latency (s)    : {rpt['max_latency_s']}")
    print(f"  Avg health before  : {rpt['avg_health_before']:.2%}")
    print(f"  Avg health after   : {rpt['avg_health_after']:.2%}")
    print("  Avg mem delta (MB) : " + str(rpt['avg_memory_delta_mb']) + " MB")
    print("  Peak memory (MB)   : " + str(rpt['peak_memory_mb']) + " MB")
    print("  All converged?     : " + str(rpt['all_converged']))
    print("-" * _WIDTH)
