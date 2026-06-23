"""
tests/test_dashboard.py

Unit tests for src/dashboard/health_dashboard.py — Day 14.

Tests focus on the data layer (load_audit_log, extract_batch_metrics,
extract_convergence_metrics) and helper utilities.  Matplotlib rendering
is exercised via smoke tests (figure returned, no exception), not pixel checks.

Classes
-------
TestLoadAuditLog          — file reading & malformed-line handling
TestExtractBatchMetrics   — aggregation from pipeline_run records
TestExtractConvergence    — convergence metric extraction
TestHealingRate           — healing_rate calculation edge cases
TestPlotFunctions         — smoke tests: each plot function returns an Axes
TestRenderDashboard       — smoke test: full dashboard renders without error
TestPrintSummary          — print_dashboard_summary runs without exception
"""

from __future__ import annotations

import json
import math
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")   # non-interactive backend for tests

import matplotlib.pyplot as plt
import pandas as pd
import pytest

from src.dashboard.health_dashboard import (
    extract_batch_metrics,
    extract_convergence_metrics,
    load_audit_log,
    plot_convergence_chart,
    plot_fix_breakdown,
    plot_healing_rate,
    plot_issue_timeline,
    print_dashboard_summary,
    render_dashboard,
)


# ─────────────────────────────────────────────
# Fixtures / helpers
# ─────────────────────────────────────────────

def _pipeline_run_record(
    batch_id: str = "batch_001",
    timestamp: str = "2024-01-01T00:00:00+00:00",
    source_rows: int = 1000,
    healed_rows: int = 998,
    issues_detected: int = 5,
    fixes_applied: int = 3,
    fixes_held: int = 1,
    advisories: int = 1,
    fixes_failed: int = 0,
) -> dict:
    return {
        "record_type":   "pipeline_run",
        "batch_id":      batch_id,
        "timestamp":     timestamp,
        "source_rows":   source_rows,
        "healed_rows":   healed_rows,
        "summary": {
            "issues_detected": issues_detected,
            "fixes_applied":   fixes_applied,
            "fixes_held":      fixes_held,
            "advisories":      advisories,
            "fixes_failed":    fixes_failed,
        },
    }


def _write_jsonl(records: list[dict], path: Path) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r) + "\n")


def _make_metrics_df(n: int = 4) -> pd.DataFrame:
    """Synthetic metrics DataFrame with n batches."""
    records = [
        _pipeline_run_record(
            batch_id=f"batch_{i:03d}",
            timestamp=f"2024-01-{i+1:02d}T00:00:00+00:00",
            issues_detected=i * 3,
            fixes_applied=i * 2,
            fixes_held=i,
            advisories=1,
        )
        for i in range(1, n + 1)
    ]
    return extract_batch_metrics(records)


def _make_conv_df(n: int = 4) -> pd.DataFrame:
    reports = [
        {
            "batch_id":     f"batch_{i:03d}",
            "total_passes": (i % 3) + 1,
            "converged":    True,
            "stop_reason":  "converged",
        }
        for i in range(1, n + 1)
    ]
    return extract_convergence_metrics(reports)


# ─────────────────────────────────────────────
# TestLoadAuditLog
# ─────────────────────────────────────────────

class TestLoadAuditLog:
    def test_returns_list_for_valid_jsonl(self, tmp_path):
        p = tmp_path / "audit.jsonl"
        _write_jsonl([{"a": 1}, {"b": 2}], p)
        records = load_audit_log(p)
        assert isinstance(records, list)
        assert len(records) == 2

    def test_returns_empty_for_missing_file(self, tmp_path):
        records = load_audit_log(tmp_path / "nonexistent.jsonl")
        assert records == []

    def test_skips_empty_lines(self, tmp_path):
        p = tmp_path / "audit.jsonl"
        p.write_text('{"a": 1}\n\n{"b": 2}\n', encoding="utf-8")
        records = load_audit_log(p)
        assert len(records) == 2

    def test_skips_malformed_lines(self, tmp_path):
        p = tmp_path / "audit.jsonl"
        p.write_text('{"a": 1}\nNOT_JSON\n{"b": 2}\n', encoding="utf-8")
        records = load_audit_log(p)
        assert len(records) == 2

    def test_accepts_string_path(self, tmp_path):
        p = tmp_path / "audit.jsonl"
        _write_jsonl([{"x": 1}], p)
        records = load_audit_log(str(p))
        assert len(records) == 1


# ─────────────────────────────────────────────
# TestExtractBatchMetrics
# ─────────────────────────────────────────────

class TestExtractBatchMetrics:
    def test_returns_dataframe(self):
        records = [_pipeline_run_record()]
        df = extract_batch_metrics(records)
        assert isinstance(df, pd.DataFrame)

    def test_expected_columns_present(self):
        df = extract_batch_metrics([_pipeline_run_record()])
        expected = {
            "batch_id", "timestamp", "source_rows", "healed_rows",
            "healing_rate", "issues_detected", "fixes_applied",
            "fixes_held", "advisories", "fixes_failed",
        }
        assert expected.issubset(set(df.columns))

    def test_filters_non_pipeline_run_records(self):
        records = [
            _pipeline_run_record(batch_id="keep"),
            {"record_type": "diagnosis", "batch_id": "drop"},
            {"record_type": "repair",    "batch_id": "drop"},
        ]
        df = extract_batch_metrics(records)
        assert len(df) == 1
        assert df.iloc[0]["batch_id"] == "keep"

    def test_empty_records_returns_empty_df(self):
        df = extract_batch_metrics([])
        assert df.empty

    def test_no_pipeline_run_records_returns_empty_df(self):
        records = [{"record_type": "diagnosis"}]
        df = extract_batch_metrics(records)
        assert df.empty

    def test_healing_rate_computed_correctly(self):
        rec = _pipeline_run_record(source_rows=1000, healed_rows=900)
        df  = extract_batch_metrics([rec])
        assert abs(df.iloc[0]["healing_rate"] - 0.9) < 1e-9

    def test_healing_rate_full_when_no_source_rows(self):
        rec = _pipeline_run_record(source_rows=0, healed_rows=0)
        df  = extract_batch_metrics([rec])
        assert df.iloc[0]["healing_rate"] == 1.0

    def test_sorted_by_timestamp(self):
        records = [
            _pipeline_run_record(batch_id="b2", timestamp="2024-01-02T00:00:00+00:00"),
            _pipeline_run_record(batch_id="b1", timestamp="2024-01-01T00:00:00+00:00"),
        ]
        df = extract_batch_metrics(records)
        assert list(df["batch_id"]) == ["b1", "b2"]

    def test_summary_fields_mapped(self):
        rec = _pipeline_run_record(
            issues_detected=7, fixes_applied=4, fixes_held=2,
            advisories=1, fixes_failed=0,
        )
        df = extract_batch_metrics([rec])
        row = df.iloc[0]
        assert row["issues_detected"] == 7
        assert row["fixes_applied"]   == 4
        assert row["fixes_held"]      == 2
        assert row["advisories"]      == 1
        assert row["fixes_failed"]    == 0


# ─────────────────────────────────────────────
# TestExtractConvergence
# ─────────────────────────────────────────────

class TestExtractConvergence:
    def test_returns_dataframe(self):
        df = extract_convergence_metrics([])
        assert isinstance(df, pd.DataFrame)

    def test_expected_columns(self):
        df = extract_convergence_metrics([])
        assert set(df.columns) == {"batch_id", "total_passes", "converged", "stop_reason"}

    def test_empty_input_returns_empty_df(self):
        df = extract_convergence_metrics([])
        assert df.empty

    def test_extracts_fields_correctly(self):
        reports = [
            {"batch_id": "b1", "total_passes": 3, "converged": True,  "stop_reason": "converged"},
            {"batch_id": "b2", "total_passes": 5, "converged": False, "stop_reason": "max_iterations"},
        ]
        df = extract_convergence_metrics(reports)
        assert len(df) == 2
        assert df.iloc[0]["total_passes"] == 3
        assert df.iloc[1]["converged"] == False  # noqa: E712  (np.False_ != is False)

    def test_missing_fields_default_gracefully(self):
        reports = [{}]
        df = extract_convergence_metrics(reports)
        assert len(df) == 1
        assert df.iloc[0]["total_passes"] == 0
        assert df.iloc[0]["converged"] == False  # noqa: E712


# ─────────────────────────────────────────────
# TestPlotFunctions — smoke tests
# ─────────────────────────────────────────────

class TestPlotFunctions:
    """Each plot function should return an Axes without raising."""

    def setup_method(self):
        self.metrics = _make_metrics_df(4)
        self.conv    = _make_conv_df(4)

    def teardown_method(self):
        plt.close("all")

    def test_plot_issue_timeline_returns_axes(self):
        ax = plot_issue_timeline(self.metrics)
        assert isinstance(ax, plt.Axes)

    def test_plot_fix_breakdown_returns_axes(self):
        ax = plot_fix_breakdown(self.metrics)
        assert isinstance(ax, plt.Axes)

    def test_plot_convergence_chart_returns_axes(self):
        ax = plot_convergence_chart(self.conv)
        assert isinstance(ax, plt.Axes)

    def test_plot_healing_rate_returns_axes(self):
        ax = plot_healing_rate(self.metrics)
        assert isinstance(ax, plt.Axes)

    def test_plot_accepts_external_ax(self):
        _, ax = plt.subplots()
        result = plot_issue_timeline(self.metrics, ax=ax)
        assert result is ax


# ─────────────────────────────────────────────
# TestRenderDashboard — smoke test
# ─────────────────────────────────────────────

class TestRenderDashboard:
    def teardown_method(self):
        plt.close("all")

    def test_returns_figure(self):
        fig = render_dashboard(
            metrics_df=_make_metrics_df(3),
            conv_df=_make_conv_df(3),
        )
        assert isinstance(fig, plt.Figure)

    def test_accepts_log_path(self, tmp_path):
        p = tmp_path / "audit.jsonl"
        _write_jsonl([_pipeline_run_record()], p)
        fig = render_dashboard(log_path=p)
        assert isinstance(fig, plt.Figure)

    def test_raises_without_data(self):
        with pytest.raises(ValueError):
            render_dashboard()

    def test_saves_to_disk(self, tmp_path):
        out = tmp_path / "dashboard.png"
        render_dashboard(
            metrics_df=_make_metrics_df(2),
            conv_df=_make_conv_df(2),
            save_path=out,
        )
        assert out.exists() and out.stat().st_size > 0

    def test_empty_data_renders_without_crash(self):
        fig = render_dashboard(
            metrics_df=pd.DataFrame(),
            conv_df=pd.DataFrame(),
        )
        assert isinstance(fig, plt.Figure)


# ─────────────────────────────────────────────
# TestPrintSummary — no exception
# ─────────────────────────────────────────────

class TestPrintSummary:
    def test_runs_without_exception(self, capsys):
        print_dashboard_summary(_make_metrics_df(3), _make_conv_df(3))
        out = capsys.readouterr().out
        assert "Pipeline Health Summary" in out

    def test_handles_empty_df(self, capsys):
        print_dashboard_summary(pd.DataFrame())
        out = capsys.readouterr().out
        assert "No batch data" in out
