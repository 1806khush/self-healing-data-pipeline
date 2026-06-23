"""
streamlit_dashboard.py — Self-Healing Pipeline Quality Dashboard

Run from the project root:
    streamlit run streamlit_dashboard.py

Install deps first (one-time):
    pip install streamlit plotly

The dashboard runs a fast synthetic simulation — no Ollama / LangGraph
required.  Scenario effects are realistic:
  • health_before  driven by fault type and intensity
  • health_after   recovers to near-perfect after healing
  • latency        scales with fault complexity
  • issues         match the scenario profile
"""

from __future__ import annotations

import time
import random
import math

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

# ──────────────────────────────────────────────────────────────────────────────
# Page config
# ──────────────────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Self-Healing Pipeline Dashboard",
    page_icon="🔧",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ──────────────────────────────────────────────────────────────────────────────
# Fault scenario profiles
# ──────────────────────────────────────────────────────────────────────────────

SCENARIO_PROFILES: dict[str, dict] = {
    "clean":        {"issues_lo": 0,  "issues_hi": 0,  "lat_base": 0.10, "heal_prob": 1.0},
    "nulls":        {"issues_lo": 1,  "issues_hi": 2,  "lat_base": 0.35, "heal_prob": 0.95},
    "outliers":     {"issues_lo": 1,  "issues_hi": 2,  "lat_base": 0.30, "heal_prob": 0.95},
    "mixed":        {"issues_lo": 2,  "issues_hi": 4,  "lat_base": 0.55, "heal_prob": 0.90},
    "heavy_nulls":  {"issues_lo": 2,  "issues_hi": 4,  "lat_base": 0.45, "heal_prob": 0.88},
    "type_errors":  {"issues_lo": 1,  "issues_hi": 3,  "lat_base": 0.40, "heal_prob": 0.92},
    "schema_drift": {"issues_lo": 1,  "issues_hi": 2,  "lat_base": 0.50, "heal_prob": 0.85},
    "worst_case":   {"issues_lo": 4,  "issues_hi": 8,  "lat_base": 0.90, "heal_prob": 0.80},
}

SCENARIO_LABELS = list(SCENARIO_PROFILES.keys())

PRESET_SCHEDULES: dict[str, list[str]] = {
    "Quick (8 batches)": [
        "clean", "nulls", "outliers", "mixed",
        "clean", "worst_case", "schema_drift", "clean",
    ],
    "Standard (16 batches)": [
        "clean", "clean", "nulls", "outliers", "clean",
        "mixed", "heavy_nulls", "clean", "type_errors",
        "schema_drift", "clean", "worst_case", "nulls",
        "clean", "outliers", "clean",
    ],
    "Full stress (24 batches)": [
        "clean", "clean", "nulls", "outliers", "mixed",
        "clean", "heavy_nulls", "type_errors", "schema_drift",
        "clean", "worst_case", "nulls", "clean", "outliers",
        "mixed", "clean", "heavy_nulls", "worst_case",
        "clean", "schema_drift", "type_errors", "nulls",
        "clean", "clean",
    ],
}

# ──────────────────────────────────────────────────────────────────────────────
# Synthetic batch generator
# ──────────────────────────────────────────────────────────────────────────────

def _health(issues: int) -> float:
    return round(max(0.0, 1.0 - min(1.0, issues / 10)), 4)


def simulate_batch(
    batch_index: int,
    scenario: str,
    batch_size: int,
    rng: np.random.Generator,
) -> dict:
    p = SCENARIO_PROFILES[scenario]
    issues_before = int(rng.integers(p["issues_lo"], p["issues_hi"] + 1)) if scenario != "clean" else 0
    healed = rng.random() < p["heal_prob"]
    issues_after = 0 if healed else int(rng.integers(1, max(2, issues_before)))
    latency = round(
        p["lat_base"] + rng.uniform(0.02, 0.12) + issues_before * 0.05,
        4,
    )
    applied = max(0, issues_before - issues_after)
    return {
        "batch_id":      f"stream_{batch_index:04d}",
        "batch_index":   batch_index,
        "scenario":      scenario,
        "batch_size":    batch_size,
        "issues_before": issues_before,
        "issues_after":  issues_after,
        "health_before": _health(issues_before),
        "health_after":  _health(issues_after),
        "applied":       applied,
        "latency_s":     latency,
        "error":         None,
    }

# ──────────────────────────────────────────────────────────────────────────────
# Plotly figure builder
# ──────────────────────────────────────────────────────────────────────────────

COLOURS = {
    "before":  "#EF5350",
    "after":   "#42A5F5",
    "clean":   "#66BB6A",
    "fault":   "#FFA726",
    "error":   "#EF5350",
    "heal":    "#26A69A",
}


def _cumulative_heal_rate(results: list[dict]) -> list[float]:
    rates, n_fault, n_healed = [], 0, 0
    for r in results:
        if r["scenario"] != "clean":
            n_fault += 1
            if r["issues_after"] == 0:
                n_healed += 1
        rates.append(n_healed / n_fault if n_fault > 0 else 1.0)
    return rates


def build_figure(results: list[dict]) -> go.Figure:
    n = len(results)
    if n == 0:
        fig = make_subplots(rows=2, cols=2,
                            subplot_titles=["Health Timeline", "Healing Rate",
                                            "Latency Profile", "Live Stats"])
        fig.update_layout(height=600, template="plotly_white")
        return fig

    labels     = [r["scenario"][:6] for r in results]
    hb         = [r["health_before"] for r in results]
    ha         = [r["health_after"]  for r in results]
    lats       = [r["latency_s"]     for r in results]
    is_fault   = [r["scenario"] != "clean" for r in results]
    is_error   = [bool(r.get("error")) for r in results]
    heal_rates = _cumulative_heal_rate(results)

    lat_colours = [
        COLOURS["error"] if e else (COLOURS["fault"] if f else COLOURS["clean"])
        for f, e in zip(is_fault, is_error)
    ]

    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=[
            "Health Before vs After Healing",
            "Cumulative Healing Rate (Faulted Batches)",
            "Per-Batch Latency",
            "Live Stats",
        ],
        specs=[[{}, {}], [{}, {"type": "table"}]],
        vertical_spacing=0.18,
        horizontal_spacing=0.10,
    )

    # Panel 1 — health bars
    x = list(range(n))
    fig.add_trace(go.Bar(name="Before", x=x, y=hb, marker_color=COLOURS["before"],
                          opacity=0.8, width=0.35,
                          offset=-0.18, text=labels,
                          hovertemplate="Batch %{x}<br>Scenario: %{text}<br>Health: %{y:.0%}<extra>Before</extra>"),
                  row=1, col=1)
    fig.add_trace(go.Bar(name="After", x=x, y=ha, marker_color=COLOURS["after"],
                          opacity=0.9, width=0.35,
                          offset=0.18, text=labels,
                          hovertemplate="Batch %{x}<br>Scenario: %{text}<br>Health: %{y:.0%}<extra>After</extra>"),
                  row=1, col=1)
    fig.add_hline(y=1.0, line_dash="dash", line_color="grey", line_width=1, row=1, col=1)
    fig.update_yaxes(tickformat=".0%", range=[0, 1.15], row=1, col=1)

    # Panel 2 — cumulative healing rate
    fig.add_trace(go.Scatter(x=x, y=heal_rates,
                              mode="lines+markers", line=dict(color=COLOURS["heal"], width=2),
                              marker=dict(size=5),
                              fill="tozeroy", fillcolor="rgba(38,166,154,0.1)",
                              name="Heal rate",
                              hovertemplate="Batch %{x}<br>Heal rate: %{y:.0%}<extra></extra>"),
                  row=1, col=2)
    fig.add_hline(y=1.0, line_dash="dash", line_color="grey", line_width=1, row=1, col=2)
    fig.update_yaxes(tickformat=".0%", range=[-0.05, 1.15], row=1, col=2)

    # Panel 3 — latency bars
    fig.add_trace(go.Bar(x=x, y=lats, marker_color=lat_colours,
                          opacity=0.85, name="Latency",
                          hovertemplate="Batch %{x}<br>Latency: %{y:.3f}s<extra></extra>"),
                  row=2, col=1)
    avg_lat = float(np.mean(lats))
    fig.add_hline(y=avg_lat, line_dash="dash", line_color="steelblue",
                  annotation_text=f"avg {avg_lat:.3f}s",
                  annotation_position="top right",
                  row=2, col=1)
    fig.update_yaxes(title_text="seconds", row=2, col=1)

    # Panel 4 — stats table
    n_fault    = sum(is_fault)
    n_healed   = sum(1 for r in results if r["scenario"] != "clean" and r["issues_after"] == 0)
    heal_pct   = f"{n_healed / n_fault:.0%}" if n_fault else "N/A"
    avg_hb     = np.mean(hb)
    avg_ha     = np.mean(ha)
    total_fix  = sum(r.get("applied", 0) for r in results)
    throughput = n / sum(lats) if sum(lats) > 0 else 0

    stat_keys = [
        "Batches", "Faulted", "Fully healed",
        "Heal rate", "Avg health before", "Avg health after",
        "Health delta", "Total fixes", "Avg latency", "Throughput",
    ]
    stat_vals = [
        str(n), str(n_fault), str(n_healed),
        heal_pct,
        f"{avg_hb:.1%}", f"{avg_ha:.1%}",
        f"{avg_ha - avg_hb:+.1%}",
        str(total_fix),
        f"{avg_lat:.3f} s",
        f"{throughput:.1f} bat/s",
    ]
    fig.add_trace(go.Table(
        header=dict(values=["Metric", "Value"],
                    fill_color="#42A5F5",
                    font=dict(color="white", size=12),
                    align="left"),
        cells=dict(values=[stat_keys, stat_vals],
                   fill_color=[["#F5F5F5", "white"] * 5],
                   align="left", font=dict(size=12),
                   height=24),
    ), row=2, col=2)

    fig.update_layout(
        height=620,
        template="plotly_white",
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        barmode="overlay",
        margin=dict(t=60, b=40, l=40, r=40),
    )
    return fig

# ──────────────────────────────────────────────────────────────────────────────
# Sidebar
# ──────────────────────────────────────────────────────────────────────────────

st.sidebar.title("🔧 Self-Healing Pipeline")
st.sidebar.markdown("---")

preset_name = st.sidebar.selectbox(
    "Fault schedule",
    list(PRESET_SCHEDULES.keys()),
    index=1,
)
schedule = PRESET_SCHEDULES[preset_name]
st.sidebar.caption(f"{len(schedule)} batches · "
                   f"{sum(1 for s in schedule if s != 'clean')} faulted")

batch_size = st.sidebar.slider("Batch size (rows)", 50, 500, 200, step=50)
rng_seed   = st.sidebar.number_input("Random seed", value=27, step=1)
speed      = st.sidebar.select_slider(
    "Animation speed",
    options=["Slow (1 s)", "Normal (0.4 s)", "Fast (0.1 s)"],
    value="Normal (0.4 s)",
)
pause_map  = {"Slow (1 s)": 1.0, "Normal (0.4 s)": 0.4, "Fast (0.1 s)": 0.1}
pause_s    = pause_map[speed]

st.sidebar.markdown("---")
st.sidebar.markdown("**Colour legend**")
st.sidebar.markdown("🟩 Clean batch")
st.sidebar.markdown("🟧 Faulted batch")
st.sidebar.markdown("🟥 Error batch")

# ──────────────────────────────────────────────────────────────────────────────
# Main area
# ──────────────────────────────────────────────────────────────────────────────

st.title("Self-Healing Data Pipeline — Live Quality Dashboard")
st.caption("Simulates the 5-agent LangGraph pipeline processing a scripted fault schedule in real time.")

col_run, col_status = st.columns([1, 4])
run_btn   = col_run.button("▶  Run Live Demo", type="primary", use_container_width=True)
status_ph = col_status.empty()

chart_ph  = st.empty()
table_ph  = st.empty()

# Show empty figure on load
chart_ph.plotly_chart(build_figure([]), use_container_width=True)

# ──────────────────────────────────────────────────────────────────────────────
# Run
# ──────────────────────────────────────────────────────────────────────────────

if run_btn:
    rng     = np.random.default_rng(int(rng_seed))
    results = []

    for i, scenario in enumerate(schedule):
        result = simulate_batch(i, scenario, batch_size, rng)
        results.append(result)

        # Update status
        fault_tag = "" if scenario == "clean" else f" ⚠ {scenario}"
        status_ph.info(
            f"Batch {i+1}/{len(schedule)} — **{scenario}**{fault_tag}  "
            f"| health {result['health_before']:.0%} → {result['health_after']:.0%}  "
            f"| {result['latency_s']:.3f}s"
        )

        # Update chart
        chart_ph.plotly_chart(build_figure(results), use_container_width=True)

        # Update running table
        rows = [{
            "Batch": r["batch_id"],
            "Scenario": r["scenario"],
            "Issues before": r["issues_before"],
            "Issues after": r["issues_after"],
            "Health before": f"{r['health_before']:.0%}",
            "Health after": f"{r['health_after']:.0%}",
            "Fixes applied": r["applied"],
            "Latency (s)": r["latency_s"],
        } for r in results]
        table_ph.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        time.sleep(pause_s)

    # Final status
    n_fault  = sum(1 for r in results if r["scenario"] != "clean")
    n_healed = sum(1 for r in results if r["scenario"] != "clean" and r["issues_after"] == 0)
    heal_pct = n_healed / n_fault if n_fault else 1.0
    status_ph.success(
        f"✅ Completed {len(results)} batches — "
        f"heal rate **{heal_pct:.0%}** · "
        f"avg latency **{np.mean([r['latency_s'] for r in results]):.3f}s**"
    )
