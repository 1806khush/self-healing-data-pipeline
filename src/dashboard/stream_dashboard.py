"""
src/dashboard/stream_dashboard.py

Live-Updating Quality Dashboard — Day 27.

Wraps ControlledStreamSimulator to provide a real-time 4-panel matplotlib
dashboard that refreshes after every batch:

  Panel 1  Health timeline  — health_before (red) vs health_after (blue), per batch
  Panel 2  Healing rate     — cumulative % of faulted batches fully healed (line)
  Panel 3  Latency profile  — per-batch wall-clock time (bar, colour-coded)
  Panel 4  Live stats       — rolling text summary (counts, rates, throughput)

Usage (Jupyter — live updates via clear_output)
───────────────────────────────────────────────
    from src.simulation.controlled_stream import ControlledStreamSimulator
    from src.dashboard.stream_dashboard   import StreamDashboard

    sim     = ControlledStreamSimulator(clean_df, profile, schedule, rng_seed=27)
    dash    = StreamDashboard(sim)
    results = dash.run_live(batch_size=200)          # figure updates after each batch
    fig     = dash.render_final(results)             # static summary figure
    report  = StreamDashboard.summary(results)

Usage (non-Jupyter / script — plt.pause animation)
───────────────────────────────────────────────────
    results = dash.run_live(batch_size=200, jupyter=False)
"""

from __future__ import annotations

import time
from typing import Any

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

# ──────────────────────────────────────────────────────────────────────────────
# Colour palette
# ──────────────────────────────────────────────────────────────────────────────

PALETTE = {
    "health_before": "#EF5350",   # red
    "health_after":  "#42A5F5",   # blue
    "clean_lat":     "#66BB6A",   # green
    "fault_lat":     "#FFA726",   # orange
    "error_lat":     "#EF5350",   # red
    "heal_line":     "#26A69A",   # teal
    "fault_bg":      "#FFF3E0",   # light orange (fault batch bg)
    "text_good":     "#2E7D32",
    "text_warn":     "#E65100",
}

_SCENARIO_COLOURS: dict[str, str] = {
    "clean":        "#81C784",
    "nulls":        "#FFB74D",
    "outliers":     "#FF8A65",
    "mixed":        "#F06292",
    "heavy_nulls":  "#CE93D8",
    "type_errors":  "#80DEEA",
    "schema_drift": "#A5D6A7",
    "worst_case":   "#EF9A9A",
    "custom":       "#B0BEC5",
}


# ──────────────────────────────────────────────────────────────────────────────
# Panel-data helpers
# ──────────────────────────────────────────────────────────────────────────────

def _compute_panel_data(results: list[dict]) -> dict:
    """
    Extract arrays from per-batch result dicts for dashboard panels.

    Returns a dict with keys:
        indices, scenarios, health_before, health_after,
        latencies, is_fault, is_error,
        cumulative_heal_rate, n_faulted_seen, n_healed
    """
    if not results:
        return {
            "indices": [], "scenarios": [],
            "health_before": [], "health_after": [],
            "latencies": [], "is_fault": [], "is_error": [],
            "cumulative_heal_rate": [],
            "n_faulted_seen": 0, "n_healed": 0,
        }

    indices       = [r["batch_index"]   for r in results]
    scenarios     = [r["scenario"]       for r in results]
    hb            = [r["health_before"]  for r in results]
    ha            = [r["health_after"]   for r in results]
    lats          = [r["latency_s"]      for r in results]
    is_fault      = [r["scenario"] != "clean" for r in results]
    is_error      = [bool(r.get("error")) for r in results]

    # Cumulative healing rate (faulted batches only)
    cumulative: list[float] = []
    n_fault_seen = 0
    n_healed     = 0
    for r, fault in zip(results, is_fault):
        if fault:
            n_fault_seen += 1
            if r["issues_after"] == 0 and not r.get("error"):
                n_healed += 1
        rate = (n_healed / n_fault_seen) if n_fault_seen > 0 else 1.0
        cumulative.append(rate)

    return {
        "indices":              indices,
        "scenarios":            scenarios,
        "health_before":        hb,
        "health_after":         ha,
        "latencies":            lats,
        "is_fault":             is_fault,
        "is_error":             is_error,
        "cumulative_heal_rate": cumulative,
        "n_faulted_seen":       n_fault_seen,
        "n_healed":             n_healed,
    }


def _build_stats_text(results: list[dict], pd_: dict) -> str:
    """Build the text block for Panel 4 (live stats)."""
    n          = len(results)
    n_err      = sum(pd_["is_error"])
    n_fault    = sum(pd_["is_fault"])
    n_healed   = pd_["n_healed"]
    n_faulted  = pd_["n_faulted_seen"]
    heal_rate  = (n_healed / n_faulted * 100) if n_faulted > 0 else 100.0
    avg_hb     = np.mean(pd_["health_before"]) if pd_["health_before"] else 1.0
    avg_ha     = np.mean(pd_["health_after"])  if pd_["health_after"]  else 1.0
    total_fixes= sum(r.get("applied", 0) for r in results)
    avg_lat    = np.mean(pd_["latencies"]) if pd_["latencies"] else 0.0
    throughput = n / sum(pd_["latencies"]) if sum(pd_["latencies"]) > 0 else 0.0

    lines = [
        "━" * 28,
        f"  Batches processed  : {n}",
        f"  Faulted batches    : {n_fault}",
        f"  Errors             : {n_err}",
        "",
        f"  Avg health before  : {avg_hb:.1%}",
        f"  Avg health after   : {avg_ha:.1%}",
        f"  Health delta       : {avg_ha - avg_hb:+.1%}",
        "",
        f"  Faulted batches    : {n_faulted}",
        f"  Fully healed       : {n_healed}",
        f"  Heal rate          : {heal_rate:.0f}%",
        "",
        f"  Total fixes applied: {total_fixes}",
        f"  Avg latency (s)    : {avg_lat:.3f}",
        f"  Throughput (bat/s) : {throughput:.1f}",
        "━" * 28,
    ]
    return "\n".join(lines)


# ──────────────────────────────────────────────────────────────────────────────
# Figure helpers
# ──────────────────────────────────────────────────────────────────────────────

def _create_figure(figsize: tuple[int, int], title: str) -> tuple[plt.Figure, list]:
    """Create the 4-panel figure + axes. Returns (fig, [ax1, ax2, ax3, ax4])."""
    fig = plt.figure(figsize=figsize)
    fig.suptitle(title, fontsize=13, fontweight="bold", y=0.98)
    gs  = gridspec.GridSpec(2, 2, figure=fig,
                            hspace=0.45, wspace=0.35,
                            left=0.07, right=0.97,
                            top=0.93,  bottom=0.08)
    axes = [
        fig.add_subplot(gs[0, 0]),  # Panel 1 — health timeline
        fig.add_subplot(gs[0, 1]),  # Panel 2 — cumulative heal rate
        fig.add_subplot(gs[1, 0]),  # Panel 3 — latency profile
        fig.add_subplot(gs[1, 1]),  # Panel 4 — live stats
    ]
    return fig, axes


def _draw_panels(axes: list, pd_: dict, results: list[dict]) -> None:
    """Redraw all four panels from panel data."""
    for ax in axes:
        ax.cla()

    idx = pd_["indices"]
    n   = len(idx)

    # ── Panel 1: Health timeline ─────────────────────────────────────────────
    ax1 = axes[0]
    if n:
        x     = np.arange(n)
        width = 0.35
        bars_b = ax1.bar(x - width / 2, pd_["health_before"],
                         width, color=PALETTE["health_before"],
                         alpha=0.75, label="Before healing", zorder=3)
        bars_a = ax1.bar(x + width / 2, pd_["health_after"],
                         width, color=PALETTE["health_after"],
                         alpha=0.85, label="After healing",  zorder=3)
        # Fault-batch background shading
        for i, fault in enumerate(pd_["is_fault"]):
            if fault:
                ax1.axvspan(i - 0.5, i + 0.5, alpha=0.12,
                            color=PALETTE["fault_bg"], zorder=0)
        ax1.set_xlim(-0.6, n - 0.4)
        ax1.set_xticks(x)
        ax1.set_xticklabels(
            [s[:4] for s in pd_["scenarios"]],
            rotation=45, ha="right", fontsize=7
        )
    ax1.set_ylim(0, 1.12)
    ax1.axhline(1.0, color="grey", lw=0.8, ls="--", zorder=2)
    ax1.set_ylabel("Health score")
    ax1.set_title("Health Before / After Healing", fontsize=10)
    ax1.legend(fontsize=8, loc="lower left")
    ax1.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))

    # ── Panel 2: Cumulative healing rate ─────────────────────────────────────
    ax2 = axes[1]
    if n:
        ax2.plot(range(n), pd_["cumulative_heal_rate"],
                 color=PALETTE["heal_line"], lw=2, marker="o", ms=4, zorder=3)
        ax2.fill_between(range(n), pd_["cumulative_heal_rate"],
                         alpha=0.15, color=PALETTE["heal_line"])
        ax2.set_xlim(-0.5, n - 0.5)
    ax2.set_ylim(-0.05, 1.12)
    ax2.axhline(1.0, color="grey", lw=0.8, ls="--")
    ax2.set_xlabel("Batch index")
    ax2.set_ylabel("Cumulative heal rate")
    ax2.set_title("Cumulative Healing Rate (Faulted Batches)", fontsize=10)
    ax2.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))

    # ── Panel 3: Latency ─────────────────────────────────────────────────────
    ax3 = axes[2]
    if n:
        lat_colors = []
        for fault, err in zip(pd_["is_fault"], pd_["is_error"]):
            if err:
                lat_colors.append(PALETTE["error_lat"])
            elif fault:
                lat_colors.append(PALETTE["fault_lat"])
            else:
                lat_colors.append(PALETTE["clean_lat"])
        ax3.bar(range(n), pd_["latencies"],
                color=lat_colors, alpha=0.8, width=0.7, zorder=3)
        avg_lat = np.mean(pd_["latencies"])
        ax3.axhline(avg_lat, color="steelblue", lw=1.5, ls="--",
                    label=f"Avg {avg_lat:.3f}s")
        ax3.legend(fontsize=8)
        ax3.set_xlim(-0.5, n - 0.5)
    ax3.set_xlabel("Batch index")
    ax3.set_ylabel("Latency (s)")
    ax3.set_title("Per-Batch Latency  (green=clean, orange=fault, red=error)",
                  fontsize=9)

    # ── Panel 4: Live stats text ──────────────────────────────────────────────
    ax4 = axes[3]
    ax4.axis("off")
    stats = _build_stats_text(results, pd_)
    ax4.text(0.05, 0.95, stats,
             transform=ax4.transAxes,
             fontsize=9, family="monospace",
             va="top", ha="left",
             bbox=dict(boxstyle="round,pad=0.4",
                       facecolor="#F5F5F5", edgecolor="#BDBDBD"))
    ax4.set_title("Live Stats", fontsize=10)


# ──────────────────────────────────────────────────────────────────────────────
# StreamDashboard
# ──────────────────────────────────────────────────────────────────────────────

class StreamDashboard:
    """
    Live-updating quality dashboard for streaming pipeline demo.

    Parameters
    ----------
    simulator : ControlledStreamSimulator
        Configured simulator with a fault schedule.
    title     : str
        Figure title displayed at the top.
    figsize   : tuple[int, int]
        Matplotlib figure size (width, height) in inches.
    """

    def __init__(
        self,
        simulator,
        title:   str             = "Day 27 — Live Quality Dashboard",
        figsize: tuple[int, int] = (16, 9),
    ) -> None:
        self._sim    = simulator
        self._title  = title
        self._figsize = figsize
        self._results: list[dict] = []

    # ── Public API ────────────────────────────────────────────────────────────

    def run_live(
        self,
        batch_size: int  = 200,
        prefix:     str  = "stream",
        jupyter:    bool = True,
        pause_s:    float = 0.05,
    ) -> list[dict]:
        """
        Run the simulation with a live-updating dashboard.

        After every batch the figure is refreshed:
          • In Jupyter  : IPython clear_output + display (flicker-free).
          • Elsewhere   : plt.pause(pause_s) for a simple animation loop.

        Args:
            batch_size : Rows per batch.
            prefix     : Batch ID prefix (e.g. "stream" → "stream_0003").
            jupyter    : True  = use IPython display (Jupyter notebook).
                         False = use plt.pause (scripts / terminals).
            pause_s    : Pause duration (seconds) between frames when
                         jupyter=False.

        Returns:
            List of per-batch result dicts (same schema as
            ControlledStreamSimulator.run_live).
        """
        from src.evaluation.agent_evaluator import run_agent_iterative

        self._results = []
        fig, axes = _create_figure(self._figsize, self._title)

        if not jupyter:
            plt.ion()
            plt.show(block=False)

        sim = self._sim
        for i, entry in enumerate(sim._schedule):
            batch_id         = f"{prefix}_{i:04d}"
            scenario, config = sim._resolve_entry(entry)

            df           = sim._sample_batch(batch_size)
            broken_df, manifest = sim._inject(df, config, scenario, batch_id)

            issues_before = sim._issues_on(broken_df, sim._profile, batch_id)

            t0    = time.perf_counter()
            state = run_agent_iterative(broken_df, sim._profile, batch_id=batch_id)
            latency = round(time.perf_counter() - t0, 4)

            _healed      = state.get("healed_df")
            healed_df    = _healed if _healed is not None else broken_df
            issues_after = sim._issues_on(healed_df, sim._profile, batch_id + "_post")

            fr_sum  = (state.get("fixer_report") or {}).get("summary", {})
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
                "health_before": round(max(0.0, 1.0 - min(1.0, max(0, issues_before) / 10)), 4),
                "health_after":  round(max(0.0, 1.0 - min(1.0, max(0, issues_after)  / 10)), 4),
                "passes":        passes,
                "applied":       applied,
                "advisory":      advisory,
                "latency_s":     latency,
                "error":         error,
                "manifest":      manifest,
                "state":         state,
            }
            self._results.append(result)

            # Refresh figure
            pd_ = _compute_panel_data(self._results)
            _draw_panels(axes, pd_, self._results)
            fig.canvas.draw_idle()

            if jupyter:
                try:
                    from IPython.display import clear_output, display
                    clear_output(wait=True)
                    display(fig)
                except ImportError:
                    plt.pause(pause_s)
            else:
                plt.pause(pause_s)

        if not jupyter:
            plt.ioff()

        plt.close(fig)
        return self._results

    def render_final(self, results: list[dict] | None = None) -> plt.Figure:
        """
        Render a static summary figure from completed results.

        Args:
            results : Per-batch result list.  Defaults to the last run_live output.

        Returns:
            matplotlib Figure (caller owns it — call plt.show() or savefig()).
        """
        data = results if results is not None else self._results
        pd_  = _compute_panel_data(data)
        fig, axes = _create_figure(self._figsize,
                                   self._title + "  [Final Summary]")
        _draw_panels(axes, pd_, data)
        return fig

    # ── Class-level aggregation ───────────────────────────────────────────────

    @staticmethod
    def summary(results: list[dict]) -> dict:
        """
        Aggregate per-batch results into a dashboard-level summary.

        Returns
        -------
        dict with keys:
            total_batches, clean_batches, faulted_batches, error_batches,
            multi_pass, total_applied, avg_latency_s, p95_latency_s,
            avg_health_before, avg_health_after, healing_delta,
            heal_rate, all_converged, total_memory_s
        """
        n = len(results)
        if n == 0:
            return {
                "total_batches": 0, "clean_batches": 0,
                "faulted_batches": 0, "error_batches": 0,
                "multi_pass": 0, "total_applied": 0,
                "avg_latency_s": 0.0, "p95_latency_s": 0.0,
                "avg_health_before": 1.0, "avg_health_after": 1.0,
                "healing_delta": 0.0, "heal_rate": 1.0,
                "all_converged": True, "total_runtime_s": 0.0,
            }

        faulted  = [r for r in results if r["scenario"] != "clean"]
        errors   = [r for r in results if r.get("error")]
        lats     = [r["latency_s"] for r in results]
        healed   = [r for r in faulted
                    if r["issues_after"] == 0 and not r.get("error")]

        avg_hb   = float(np.mean([r["health_before"] for r in results]))
        avg_ha   = float(np.mean([r["health_after"]  for r in results]))
        heal_rate = len(healed) / len(faulted) if faulted else 1.0

        return {
            "total_batches":    n,
            "clean_batches":    n - len(faulted),
            "faulted_batches":  len(faulted),
            "error_batches":    len(errors),
            "multi_pass":       sum(1 for r in results if r.get("passes", 0) > 1),
            "total_applied":    sum(r.get("applied", 0) for r in results),
            "avg_latency_s":    round(float(np.mean(lats)), 4),
            "p95_latency_s":    round(float(np.percentile(lats, 95)), 4),
            "avg_health_before": round(avg_hb, 4),
            "avg_health_after":  round(avg_ha, 4),
            "healing_delta":     round(avg_ha - avg_hb, 4),
            "heal_rate":         round(heal_rate, 4),
            "all_converged":     all(r["issues_after"] == 0 for r in results
                                     if not r.get("error")),
            "total_runtime_s":   round(sum(lats), 3),
        }
