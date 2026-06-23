"""
tests/test_stream_dashboard.py

Test suite for StreamDashboard — Day 27.

Classes
-------
TestComputePanelData      (9 tests) — _compute_panel_data helper
TestBuildStatsText        (5 tests) — _build_stats_text helper
TestStreamDashboardInit   (5 tests) — constructor validation
TestStreamDashboardSummary(10 tests) — StreamDashboard.summary()
TestFigureCreation        (5 tests) — _create_figure helper
TestDrawPanels            (6 tests) — _draw_panels doesn't crash
TestRenderFinal           (5 tests) — render_final() returns valid Figure
TestEdgeCases             (8 tests) — empty results, all-clean, all-faulted, errors
"""

from __future__ import annotations

import sys
import os

import matplotlib
matplotlib.use("Agg")          # non-interactive backend for CI
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.dashboard.stream_dashboard import (
    StreamDashboard,
    _compute_panel_data,
    _build_stats_text,
    _create_figure,
    _draw_panels,
)


# ──────────────────────────────────────────────────────────────────────────────
# Fixtures
# ──────────────────────────────────────────────────────────────────────────────

def _make_result(
    batch_index:   int   = 0,
    scenario:      str   = "clean",
    issues_before: int   = 0,
    issues_after:  int   = 0,
    latency_s:     float = 0.15,
    passes:        int   = 1,
    applied:       int   = 0,
    error:         str | None = None,
) -> dict:
    """Factory for a minimal result dict."""
    hb = round(max(0.0, 1.0 - min(1.0, max(0, issues_before) / 10)), 4)
    ha = round(max(0.0, 1.0 - min(1.0, max(0, issues_after)  / 10)), 4)
    return {
        "batch_id":      f"stream_{batch_index:04d}",
        "batch_index":   batch_index,
        "scenario":      scenario,
        "batch_size":    100,
        "issues_before": issues_before,
        "issues_after":  issues_after,
        "health_before": hb,
        "health_after":  ha,
        "passes":        passes,
        "applied":       applied,
        "advisory":      0,
        "latency_s":     latency_s,
        "error":         error,
        "manifest":      {},
        "state":         {},
    }


def _make_results_mixed() -> list[dict]:
    """16-entry mixed result list covering all scenarios."""
    schedule = [
        ("clean",       0, 0),
        ("clean",       0, 0),
        ("nulls",       1, 0),
        ("outliers",    1, 0),
        ("clean",       0, 0),
        ("mixed",       2, 0),
        ("clean",       0, 0),
        ("heavy_nulls", 2, 0),
        ("clean",       0, 0),
        ("type_errors", 1, 0),
        ("clean",       0, 0),
        ("worst_case",  4, 0),
        ("schema_drift",2, 0),
        ("clean",       0, 0),
        ("nulls",       1, 0),
        ("clean",       0, 0),
    ]
    return [
        _make_result(i, sc, ib, ia, latency_s=0.1 + i * 0.01, passes=2 if ib > 0 else 1)
        for i, (sc, ib, ia) in enumerate(schedule)
    ]


class _FakeSim:
    """Minimal simulator stub for constructor tests."""
    def __init__(self):
        self._schedule = ["clean", "nulls", "clean"]
        self._profile  = {}


# ──────────────────────────────────────────────────────────────────────────────
# TestComputePanelData
# ──────────────────────────────────────────────────────────────────────────────

class TestComputePanelData:

    def test_empty_returns_empty_lists(self):
        pd_ = _compute_panel_data([])
        assert pd_["indices"] == []
        assert pd_["health_before"] == []
        assert pd_["cumulative_heal_rate"] == []

    def test_indices_match_batch_index(self):
        results = [_make_result(i) for i in range(5)]
        pd_ = _compute_panel_data(results)
        assert pd_["indices"] == [0, 1, 2, 3, 4]

    def test_is_fault_correct(self):
        results = [
            _make_result(0, "clean"),
            _make_result(1, "nulls"),
            _make_result(2, "clean"),
            _make_result(3, "worst_case"),
        ]
        pd_ = _compute_panel_data(results)
        assert pd_["is_fault"] == [False, True, False, True]

    def test_health_before_extracted(self):
        results = [_make_result(0, "nulls", issues_before=2)]
        pd_ = _compute_panel_data(results)
        assert abs(pd_["health_before"][0] - 0.8) < 1e-6

    def test_health_after_extracted(self):
        results = [_make_result(0, "nulls", issues_before=2, issues_after=0)]
        pd_ = _compute_panel_data(results)
        assert pd_["health_after"][0] == 1.0

    def test_cumulative_heal_rate_clean_only(self):
        results = [_make_result(i, "clean") for i in range(4)]
        pd_ = _compute_panel_data(results)
        # No faulted batches → rate stays at 1.0
        assert all(r == 1.0 for r in pd_["cumulative_heal_rate"])

    def test_cumulative_heal_rate_all_healed(self):
        results = [
            _make_result(0, "nulls", issues_before=1, issues_after=0),
            _make_result(1, "nulls", issues_before=1, issues_after=0),
        ]
        pd_ = _compute_panel_data(results)
        assert pd_["cumulative_heal_rate"][-1] == 1.0

    def test_cumulative_heal_rate_partial(self):
        results = [
            _make_result(0, "nulls", issues_before=1, issues_after=0),  # healed
            _make_result(1, "nulls", issues_before=1, issues_after=1),  # not healed
        ]
        pd_ = _compute_panel_data(results)
        # After 2 faulted batches, 1 healed → 50%
        assert abs(pd_["cumulative_heal_rate"][-1] - 0.5) < 1e-6

    def test_is_error_flag(self):
        results = [
            _make_result(0, "nulls", error=None),
            _make_result(1, "nulls", error="SomeError"),
        ]
        pd_ = _compute_panel_data(results)
        assert pd_["is_error"] == [False, True]


# ──────────────────────────────────────────────────────────────────────────────
# TestBuildStatsText
# ──────────────────────────────────────────────────────────────────────────────

class TestBuildStatsText:

    def test_returns_string(self):
        results = _make_results_mixed()
        pd_ = _compute_panel_data(results)
        text = _build_stats_text(results, pd_)
        assert isinstance(text, str)

    def test_contains_batch_count(self):
        results = _make_results_mixed()
        pd_ = _compute_panel_data(results)
        text = _build_stats_text(results, pd_)
        assert "16" in text

    def test_contains_heal_rate(self):
        results = _make_results_mixed()
        pd_ = _compute_panel_data(results)
        text = _build_stats_text(results, pd_)
        assert "%" in text

    def test_empty_results_no_crash(self):
        pd_ = _compute_panel_data([])
        text = _build_stats_text([], pd_)
        assert isinstance(text, str)

    def test_contains_latency(self):
        results = [_make_result(0, latency_s=0.25)]
        pd_ = _compute_panel_data(results)
        text = _build_stats_text(results, pd_)
        assert "0.250" in text


# ──────────────────────────────────────────────────────────────────────────────
# TestStreamDashboardInit
# ──────────────────────────────────────────────────────────────────────────────

class TestStreamDashboardInit:

    def test_accepts_simulator(self):
        dash = StreamDashboard(_FakeSim())
        assert dash._sim is not None

    def test_default_title(self):
        dash = StreamDashboard(_FakeSim())
        assert "Day 27" in dash._title

    def test_custom_title(self):
        dash = StreamDashboard(_FakeSim(), title="My Dashboard")
        assert dash._title == "My Dashboard"

    def test_default_figsize(self):
        dash = StreamDashboard(_FakeSim())
        assert len(dash._figsize) == 2

    def test_results_initially_empty(self):
        dash = StreamDashboard(_FakeSim())
        assert dash._results == []


# ──────────────────────────────────────────────────────────────────────────────
# TestStreamDashboardSummary
# ──────────────────────────────────────────────────────────────────────────────

class TestStreamDashboardSummary:

    def test_empty_results(self):
        s = StreamDashboard.summary([])
        assert s["total_batches"] == 0
        assert s["all_converged"] is True
        assert s["heal_rate"] == 1.0

    def test_total_batches(self):
        results = _make_results_mixed()
        s = StreamDashboard.summary(results)
        assert s["total_batches"] == 16

    def test_clean_batches_count(self):
        results = _make_results_mixed()
        s = StreamDashboard.summary(results)
        # 8 clean in _make_results_mixed
        assert s["clean_batches"] == 8

    def test_faulted_batches_count(self):
        results = _make_results_mixed()
        s = StreamDashboard.summary(results)
        assert s["faulted_batches"] == 8

    def test_heal_rate_all_healed(self):
        results = _make_results_mixed()  # all issues_after == 0
        s = StreamDashboard.summary(results)
        assert s["heal_rate"] == 1.0

    def test_all_converged_true(self):
        results = [_make_result(i, "nulls", issues_before=1, issues_after=0)
                   for i in range(4)]
        s = StreamDashboard.summary(results)
        assert s["all_converged"] is True

    def test_all_converged_false(self):
        results = [_make_result(0, "nulls", issues_before=1, issues_after=1)]
        s = StreamDashboard.summary(results)
        assert s["all_converged"] is False

    def test_avg_latency_positive(self):
        results = _make_results_mixed()
        s = StreamDashboard.summary(results)
        assert s["avg_latency_s"] > 0

    def test_healing_delta_non_negative_when_all_healed(self):
        results = _make_results_mixed()
        s = StreamDashboard.summary(results)
        assert s["healing_delta"] >= 0

    def test_error_batches_count(self):
        results = [
            _make_result(0, "nulls", error="boom"),
            _make_result(1, "clean"),
        ]
        s = StreamDashboard.summary(results)
        assert s["error_batches"] == 1


# ──────────────────────────────────────────────────────────────────────────────
# TestFigureCreation
# ──────────────────────────────────────────────────────────────────────────────

class TestFigureCreation:

    def setup_method(self):
        plt.close("all")

    def teardown_method(self):
        plt.close("all")

    def test_returns_figure_and_axes(self):
        fig, axes = _create_figure((16, 9), "Test")
        assert isinstance(fig, plt.Figure)
        assert len(axes) == 4

    def test_figure_has_suptitle(self):
        fig, _ = _create_figure((16, 9), "My Title")
        assert fig._suptitle.get_text() == "My Title"

    def test_axes_are_subplot_axes(self):
        _, axes = _create_figure((12, 8), "Test")
        for ax in axes:
            assert hasattr(ax, "set_xlabel")

    def test_custom_figsize(self):
        fig, _ = _create_figure((20, 10), "Test")
        w, h = fig.get_size_inches()
        assert abs(w - 20) < 0.1
        assert abs(h - 10) < 0.1

    def test_four_axes_returned(self):
        _, axes = _create_figure((16, 9), "Test")
        assert len(axes) == 4


# ──────────────────────────────────────────────────────────────────────────────
# TestDrawPanels
# ──────────────────────────────────────────────────────────────────────────────

class TestDrawPanels:

    def setup_method(self):
        plt.close("all")

    def teardown_method(self):
        plt.close("all")

    def test_empty_no_crash(self):
        fig, axes = _create_figure((16, 9), "Test")
        pd_ = _compute_panel_data([])
        _draw_panels(axes, pd_, [])  # must not raise
        plt.close(fig)

    def test_single_batch(self):
        results = [_make_result(0, "clean")]
        fig, axes = _create_figure((16, 9), "Test")
        pd_ = _compute_panel_data(results)
        _draw_panels(axes, pd_, results)
        plt.close(fig)

    def test_mixed_scenarios(self):
        results = _make_results_mixed()
        fig, axes = _create_figure((16, 9), "Test")
        pd_ = _compute_panel_data(results)
        _draw_panels(axes, pd_, results)
        plt.close(fig)

    def test_panel1_has_bars(self):
        results = [_make_result(0, "nulls", issues_before=2, issues_after=0)]
        fig, axes = _create_figure((16, 9), "Test")
        pd_ = _compute_panel_data(results)
        _draw_panels(axes, pd_, results)
        assert len(axes[0].patches) > 0
        plt.close(fig)

    def test_panel3_has_bars(self):
        results = [_make_result(0, "clean", latency_s=0.2)]
        fig, axes = _create_figure((16, 9), "Test")
        pd_ = _compute_panel_data(results)
        _draw_panels(axes, pd_, results)
        assert len(axes[2].patches) > 0
        plt.close(fig)

    def test_panel4_has_text(self):
        results = _make_results_mixed()
        fig, axes = _create_figure((16, 9), "Test")
        pd_ = _compute_panel_data(results)
        _draw_panels(axes, pd_, results)
        assert len(axes[3].texts) > 0
        plt.close(fig)


# ──────────────────────────────────────────────────────────────────────────────
# TestRenderFinal
# ──────────────────────────────────────────────────────────────────────────────

class TestRenderFinal:

    def setup_method(self):
        plt.close("all")

    def teardown_method(self):
        plt.close("all")

    def test_returns_figure(self):
        dash = StreamDashboard(_FakeSim())
        results = _make_results_mixed()
        fig = dash.render_final(results)
        assert isinstance(fig, plt.Figure)
        plt.close(fig)

    def test_figure_has_four_axes(self):
        dash = StreamDashboard(_FakeSim())
        fig = dash.render_final(_make_results_mixed())
        assert len(fig.axes) == 4
        plt.close(fig)

    def test_uses_stored_results_when_none_passed(self):
        dash = StreamDashboard(_FakeSim())
        dash._results = _make_results_mixed()
        fig = dash.render_final()
        assert isinstance(fig, plt.Figure)
        plt.close(fig)

    def test_title_contains_final_summary(self):
        dash = StreamDashboard(_FakeSim(), title="My Dash")
        fig = dash.render_final(_make_results_mixed())
        title_text = fig._suptitle.get_text()
        assert "Final Summary" in title_text
        plt.close(fig)

    def test_empty_results_no_crash(self):
        dash = StreamDashboard(_FakeSim())
        fig = dash.render_final([])
        assert isinstance(fig, plt.Figure)
        plt.close(fig)


# ──────────────────────────────────────────────────────────────────────────────
# TestEdgeCases
# ──────────────────────────────────────────────────────────────────────────────

class TestEdgeCases:

    def setup_method(self):
        plt.close("all")

    def teardown_method(self):
        plt.close("all")

    def test_all_clean_heal_rate_is_one(self):
        results = [_make_result(i, "clean") for i in range(8)]
        s = StreamDashboard.summary(results)
        assert s["heal_rate"] == 1.0

    def test_all_faulted_and_healed(self):
        results = [_make_result(i, "nulls", issues_before=1, issues_after=0)
                   for i in range(6)]
        s = StreamDashboard.summary(results)
        assert s["heal_rate"] == 1.0
        assert s["all_converged"] is True

    def test_all_faulted_none_healed(self):
        results = [_make_result(i, "nulls", issues_before=1, issues_after=1)
                   for i in range(4)]
        s = StreamDashboard.summary(results)
        assert s["heal_rate"] == 0.0
        assert s["all_converged"] is False

    def test_single_batch_clean(self):
        results = [_make_result(0, "clean")]
        s = StreamDashboard.summary(results)
        assert s["total_batches"] == 1
        assert s["faulted_batches"] == 0

    def test_p95_latency_calculated(self):
        results = [_make_result(i, "clean", latency_s=float(i) * 0.01 + 0.1)
                   for i in range(20)]
        s = StreamDashboard.summary(results)
        assert s["p95_latency_s"] >= s["avg_latency_s"]

    def test_error_batch_excluded_from_converged(self):
        # Error batch should not count against all_converged
        results = [
            _make_result(0, "nulls", issues_before=1, issues_after=0),
            _make_result(1, "nulls", issues_before=1, issues_after=1,
                         error="pipeline error"),
        ]
        s = StreamDashboard.summary(results)
        # Only non-error batches checked: b000 has issues_after=0 → converged
        assert s["all_converged"] is True

    def test_large_latency_spike_in_p95(self):
        # 10 normal batches + 1 extreme spike: p95 must be >= avg
        results = [_make_result(i, "clean", latency_s=0.1) for i in range(10)]
        results.append(_make_result(10, "clean", latency_s=50.0))
        s = StreamDashboard.summary(results)
        assert s["p95_latency_s"] >= s["avg_latency_s"]
        # p95 should be meaningfully higher than the typical value
        assert s["p95_latency_s"] > 0.1

    def test_render_final_with_one_result(self):
        dash = StreamDashboard(_FakeSim())
        fig = dash.render_final([_make_result(0, "clean")])
        assert isinstance(fig, plt.Figure)
        plt.close(fig)
