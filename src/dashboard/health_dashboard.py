"""
src/dashboard/health_dashboard.py

Health Dashboard for the Self-Healing Data Pipeline — Day 14.

Reads from:
  • JSONL audit logs (produced by AuditLogger, Day 11)
  • Iterative pipeline reports (produced by run_iterative(), Day 13)

Renders a 4-panel matplotlib dashboard:
  1. Issue Timeline     — issues detected per batch (line)
  2. Fix Breakdown      — applied / held / advisory / failed per batch (stacked bar)
  3. Convergence Chart  — passes to converge per batch (bar)
  4. Healing Rate       — healed_rows / source_rows per batch (line)

Public API
----------
load_audit_log(log_path)             → list[dict]
extract_batch_metrics(records)       → pd.DataFrame
extract_convergence_metrics(reports) → pd.DataFrame
plot_issue_timeline(metrics_df, ax)
plot_fix_breakdown(metrics_df, ax)
plot_convergence_chart(conv_df, ax)
plot_healing_rate(metrics_df, ax)
render_dashboard(...)                → matplotlib.figure.Figure
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

# ──────────────────────────────────────────────────────────────────────────────
# Colour palette (consistent across all panels)
# ──────────────────────────────────────────────────────────────────────────────
PALETTE = {
    "applied":   "#2196F3",   # blue
    "held":      "#FF9800",   # amber
    "advisory":  "#9E9E9E",   # grey
    "failed":    "#F44336",   # red
    "issues":    "#673AB7",   # deep purple
    "healing":   "#4CAF50",   # green
    "passes":    "#00BCD4",   # cyan
}


# ──────────────────────────────────────────────────────────────────────────────
# Data layer
# ──────────────────────────────────────────────────────────────────────────────

def load_audit_log(log_path: str | Path) -> list[dict]:
    """
    Read a JSONL audit log and return all records as a list of dicts.

    The audit log format is one JSON object per line (produced by AuditLogger).
    Empty lines and malformed lines are silently skipped.
    """
    records: list[dict] = []
    path = Path(log_path)
    if not path.exists():
        return records
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return records


def extract_batch_metrics(records: list[dict]) -> pd.DataFrame:
    """
    Aggregate ``pipeline_run`` records from an audit log into a per-batch
    metrics DataFrame.

    Columns returned
    ----------------
    batch_id        str
    timestamp       str (ISO 8601)
    source_rows     int
    healed_rows     int
    healing_rate    float  [0, 1]
    issues_detected int
    fixes_applied   int
    fixes_held      int
    advisories      int
    fixes_failed    int

    Only records with ``record_type == "pipeline_run"`` are included.
    Records are sorted by timestamp.
    """
    rows: list[dict] = []
    for rec in records:
        if rec.get("record_type") != "pipeline_run":
            continue
        # AuditLogger flattens summary fields to the top level of the record.
        # pipeline.run() reports nest them under a "summary" key.
        # Support both: top-level wins when present.
        s = rec.get("summary", {}) or {}

        def _field(key: str) -> int:
            if key in rec:
                return rec[key] or 0
            return s.get(key, 0) or 0

        source = rec.get("source_rows", 0)
        healed = rec.get("healed_rows", source)
        rows.append({
            "batch_id":        rec.get("batch_id", ""),
            "timestamp":       rec.get("timestamp", ""),
            "source_rows":     source,
            "healed_rows":     healed,
            "healing_rate":    healed / source if source > 0 else 1.0,
            "issues_detected": _field("issues_detected"),
            "fixes_applied":   _field("fixes_applied"),
            "fixes_held":      _field("fixes_held"),
            "advisories":      _field("advisories"),
            "fixes_failed":    _field("fixes_failed"),
        })

    if not rows:
        return pd.DataFrame(columns=[
            "batch_id", "timestamp", "source_rows", "healed_rows",
            "healing_rate", "issues_detected", "fixes_applied",
            "fixes_held", "advisories", "fixes_failed",
        ])

    df = pd.DataFrame(rows).sort_values("timestamp").reset_index(drop=True)
    return df


def extract_convergence_metrics(iterative_reports: list[dict]) -> pd.DataFrame:
    """
    Summarise a list of iterative pipeline reports (from run_iterative()) into
    a per-batch convergence DataFrame.

    Columns returned
    ----------------
    batch_id     str
    total_passes int
    converged    bool
    stop_reason  str   ("converged" | "halted" | "max_iterations")
    """
    rows = [
        {
            "batch_id":     r.get("batch_id", ""),
            "total_passes": r.get("total_passes", 0),
            "converged":    r.get("converged", False),
            "stop_reason":  r.get("stop_reason", "unknown"),
        }
        for r in iterative_reports
    ]
    if not rows:
        return pd.DataFrame(columns=["batch_id", "total_passes", "converged", "stop_reason"])
    return pd.DataFrame(rows)


# ──────────────────────────────────────────────────────────────────────────────
# Plot functions
# ──────────────────────────────────────────────────────────────────────────────

def _short_labels(batch_ids: list[str], max_len: int = 12) -> list[str]:
    """Truncate long batch IDs for axis labels."""
    return [b[-max_len:] if len(b) > max_len else b for b in batch_ids]


def plot_issue_timeline(metrics_df: pd.DataFrame, ax: plt.Axes | None = None) -> plt.Axes:
    """
    Line chart: issues detected per batch over time.

    Parameters
    ----------
    metrics_df : output of extract_batch_metrics()
    ax         : matplotlib Axes to draw on; creates a new figure if None
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 4))

    x = range(len(metrics_df))
    ax.plot(x, metrics_df["issues_detected"], marker="o", linewidth=2,
            color=PALETTE["issues"], label="Issues detected")
    ax.fill_between(x, metrics_df["issues_detected"], alpha=0.15,
                    color=PALETTE["issues"])

    ax.set_title("Issue Timeline", fontweight="bold")
    ax.set_xlabel("Batch")
    ax.set_ylabel("Issues detected")
    ax.set_xticks(list(x))
    ax.set_xticklabels(_short_labels(metrics_df["batch_id"].tolist()),
                       rotation=30, ha="right", fontsize=8)
    ax.yaxis.set_major_locator(mticker.MaxNLocator(integer=True))
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    return ax


def plot_fix_breakdown(metrics_df: pd.DataFrame, ax: plt.Axes | None = None) -> plt.Axes:
    """
    Stacked bar chart: applied / held / advisory / failed per batch.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 4))

    x     = np.arange(len(metrics_df))
    cats  = ["fixes_applied", "fixes_held", "advisories", "fixes_failed"]
    names = ["Applied", "Held", "Advisory", "Failed"]
    colors = [PALETTE["applied"], PALETTE["held"], PALETTE["advisory"], PALETTE["failed"]]
    bottom = np.zeros(len(metrics_df))

    for col, name, color in zip(cats, names, colors):
        vals = metrics_df[col].to_numpy(dtype=float)
        ax.bar(x, vals, bottom=bottom, label=name, color=color, width=0.6)
        bottom += vals

    ax.set_title("Fix Breakdown per Batch", fontweight="bold")
    ax.set_xlabel("Batch")
    ax.set_ylabel("Count")
    ax.set_xticks(x)
    ax.set_xticklabels(_short_labels(metrics_df["batch_id"].tolist()),
                       rotation=30, ha="right", fontsize=8)
    ax.yaxis.set_major_locator(mticker.MaxNLocator(integer=True))
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(axis="y", alpha=0.3)
    return ax


def plot_convergence_chart(conv_df: pd.DataFrame, ax: plt.Axes | None = None) -> plt.Axes:
    """
    Bar chart: passes to converge per batch, colour-coded by stop_reason.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 4))

    reason_colors = {
        "converged":      PALETTE["healing"],
        "halted":         PALETTE["failed"],
        "max_iterations": PALETTE["held"],
        "unknown":        PALETTE["advisory"],
    }

    x      = np.arange(len(conv_df))
    colors = [reason_colors.get(r, PALETTE["advisory"]) for r in conv_df["stop_reason"]]
    ax.bar(x, conv_df["total_passes"], color=colors, width=0.6)

    # Legend patches
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor=reason_colors["converged"],      label="Converged"),
        Patch(facecolor=reason_colors["halted"],          label="Halted"),
        Patch(facecolor=reason_colors["max_iterations"],  label="Max iterations"),
    ]
    ax.legend(handles=legend_elements, fontsize=8)

    ax.set_title("Passes to Convergence per Batch", fontweight="bold")
    ax.set_xlabel("Batch")
    ax.set_ylabel("Passes")
    ax.set_xticks(x)
    ax.set_xticklabels(_short_labels(conv_df["batch_id"].tolist()),
                       rotation=30, ha="right", fontsize=8)
    ax.yaxis.set_major_locator(mticker.MaxNLocator(integer=True))
    ax.grid(axis="y", alpha=0.3)
    return ax


def plot_healing_rate(metrics_df: pd.DataFrame, ax: plt.Axes | None = None) -> plt.Axes:
    """
    Line chart: healed_rows / source_rows (healing rate) per batch.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 4))

    x = range(len(metrics_df))
    rate_pct = metrics_df["healing_rate"] * 100
    ax.plot(x, rate_pct, marker="s", linewidth=2,
            color=PALETTE["healing"], label="Healing rate")
    ax.fill_between(x, rate_pct, alpha=0.15, color=PALETTE["healing"])
    ax.axhline(100, color="gray", linestyle="--", linewidth=1, alpha=0.5)

    ax.set_title("Healing Rate per Batch", fontweight="bold")
    ax.set_xlabel("Batch")
    ax.set_ylabel("Healed rows (%)")
    ax.set_ylim(0, 105)
    ax.set_xticks(list(x))
    ax.set_xticklabels(_short_labels(metrics_df["batch_id"].tolist()),
                       rotation=30, ha="right", fontsize=8)
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    return ax


# ──────────────────────────────────────────────────────────────────────────────
# Full dashboard renderer
# ──────────────────────────────────────────────────────────────────────────────

def render_dashboard(
    metrics_df: pd.DataFrame | None = None,
    conv_df: pd.DataFrame | None = None,
    log_path: str | Path | None = None,
    iterative_reports: list[dict] | None = None,
    title: str = "Self-Healing Pipeline — Health Dashboard",
    figsize: tuple[int, int] = (16, 10),
    save_path: str | Path | None = None,
) -> plt.Figure:
    """
    Render the 4-panel health dashboard.

    Provide data via either:
      • metrics_df + conv_df  (pre-computed DataFrames)
      • log_path + iterative_reports  (raw sources — extracted automatically)

    Parameters
    ----------
    metrics_df         : output of extract_batch_metrics()
    conv_df            : output of extract_convergence_metrics()
    log_path           : path to JSONL audit log (used if metrics_df is None)
    iterative_reports  : list of run_iterative() report dicts (used if conv_df is None)
    title              : figure suptitle
    figsize            : (width, height) in inches
    save_path          : if provided, saves the figure to this path

    Returns
    -------
    matplotlib.figure.Figure
    """
    # ── Resolve data sources ──
    if metrics_df is None:
        if log_path is None:
            raise ValueError("Provide either metrics_df or log_path.")
        records    = load_audit_log(log_path)
        metrics_df = extract_batch_metrics(records)

    if conv_df is None:
        conv_df = extract_convergence_metrics(iterative_reports or [])

    # ── Build figure ──
    fig, axes = plt.subplots(2, 2, figsize=figsize)
    fig.suptitle(title, fontsize=14, fontweight="bold", y=1.01)
    plt.subplots_adjust(hspace=0.5, wspace=0.35)

    ax_tl, ax_tr = axes[0]
    ax_bl, ax_br = axes[1]

    # Panel 1: Issue timeline
    if not metrics_df.empty:
        plot_issue_timeline(metrics_df, ax=ax_tl)
    else:
        ax_tl.set_title("Issue Timeline (no data)", fontweight="bold")
        ax_tl.text(0.5, 0.5, "No data", ha="center", va="center",
                   transform=ax_tl.transAxes, color="gray")

    # Panel 2: Fix breakdown
    if not metrics_df.empty:
        plot_fix_breakdown(metrics_df, ax=ax_tr)
    else:
        ax_tr.set_title("Fix Breakdown (no data)", fontweight="bold")
        ax_tr.text(0.5, 0.5, "No data", ha="center", va="center",
                   transform=ax_tr.transAxes, color="gray")

    # Panel 3: Convergence
    if not conv_df.empty:
        plot_convergence_chart(conv_df, ax=ax_bl)
    else:
        ax_bl.set_title("Convergence (no data)", fontweight="bold")
        ax_bl.text(0.5, 0.5, "No data", ha="center", va="center",
                   transform=ax_bl.transAxes, color="gray")

    # Panel 4: Healing rate
    if not metrics_df.empty:
        plot_healing_rate(metrics_df, ax=ax_br)
    else:
        ax_br.set_title("Healing Rate (no data)", fontweight="bold")
        ax_br.text(0.5, 0.5, "No data", ha="center", va="center",
                   transform=ax_br.transAxes, color="gray")

    if save_path is not None:
        fig.savefig(save_path, bbox_inches="tight", dpi=150)

    return fig


# ──────────────────────────────────────────────────────────────────────────────
# Summary text helper
# ──────────────────────────────────────────────────────────────────────────────

def print_dashboard_summary(metrics_df: pd.DataFrame, conv_df: pd.DataFrame | None = None) -> None:
    """Print a concise text summary of dashboard metrics."""
    n = len(metrics_df)
    if n == 0:
        print("No batch data available.")
        return

    total_issues  = metrics_df["issues_detected"].sum()
    total_applied = metrics_df["fixes_applied"].sum()
    total_held    = metrics_df["fixes_held"].sum()
    total_adv     = metrics_df["advisories"].sum()
    avg_healing   = metrics_df["healing_rate"].mean() * 100

    print(f"\n{'='*60}")
    print(f"  Pipeline Health Summary  ({n} batch{'es' if n != 1 else ''})")
    print(f"{'─'*60}")
    print(f"  Total issues detected : {total_issues:,}")
    print(f"  Total fixes applied   : {total_applied:,}")
    print(f"  Total held for review : {total_held:,}")
    print(f"  Total advisories      : {total_adv:,}")
    print(f"  Avg healing rate      : {avg_healing:.1f}%")

    if conv_df is not None and not conv_df.empty:
        print(f"{'─'*60}")
        converged = conv_df["converged"].sum()
        avg_passes = conv_df["total_passes"].mean()
        print(f"  Batches converged     : {converged}/{len(conv_df)}")
        print(f"  Avg passes to converge: {avg_passes:.1f}")

    print(f"{'='*60}")
