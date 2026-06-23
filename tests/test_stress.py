"""
tests/test_stress.py

Day 26 — Stress Tester & Audit Verifier test suite.

Test classes
────────────
TestFaultCatalogue          (4)  — FAULT_SCENARIOS keys, configs, clean=None
TestScheduleBuilder         (5)  — auto schedule length, proportions, reproducible
TestBuildPipelineReport     (4)  — helper assembles correct keys from state
TestStressTesterInit        (5)  — constructor validation, defaults, fault_mix param
TestStressTesterShortRun    (8)  — 3-batch run: result keys, types, health, memory
TestCrashResilience         (4)  — bad batch raises internally, result still returned
TestMemoryTracking          (4)  — tracemalloc fields present and non-negative
TestSummaryAggregation      (6)  — summary counts, averages, all_converged
TestAuditVerifierParsing    (5)  — valid log passes, corrupt line detected
TestAuditCompleteness       (5)  — missing batch error, duplicate run error
TestAuditSchemaCheck        (5)  — missing required field detected per record_type
TestAuditStats              (4)  — stats computed correctly from pipeline_run records
TestAuditVerifierPrint      (3)  — print_report doesn't crash, passes=True shows

Total: 62 tests
"""

from __future__ import annotations

import json
import tempfile
import tracemalloc
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.stress.stress_tester import (
    StressTester,
    FAULT_SCENARIOS,
    _FAULT_NAMES,
    _pipeline_report_from_state,
    _issues_hard,
)
from src.stress.audit_verifier import AuditVerifier


# ─────────────────────────────────────────────────────────────
# Shared fixtures
# ─────────────────────────────────────────────────────────────

COLS = ["fare_amount", "trip_distance", "tip_amount", "total_amount", "passenger_count"]


def _make_df(n: int = 200) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    return pd.DataFrame({
        "fare_amount":     rng.uniform(5.0,  50.0, n),
        "trip_distance":   rng.uniform(0.5,  20.0, n),
        "tip_amount":      rng.uniform(0.0,  20.0, n),
        "total_amount":    rng.uniform(5.0, 100.0, n),
        "passenger_count": rng.integers(1, 7, n).astype(float),
    })


def _make_profile() -> dict:
    """Return the full monitor-compatible profile (matches test_controlled_stream.py format)."""
    return {
        "dataset": "stress_test",
        "schema": {
            "expected_columns": COLS,
            "expected_dtypes":  {c: "float64" for c in COLS},
        },
        "null_thresholds": {"columns": {c: 0.0 for c in COLS}},
        "value_ranges": {
            "columns": {
                "fare_amount":     {"min": 2.5,  "max": 200.0},
                "trip_distance":   {"min": 0.01, "max":  50.0},
                "tip_amount":      {"min": 0.0,  "max": 100.0},
                "total_amount":    {"min": 2.5,  "max": 300.0},
                "passenger_count": {"min": 1.0,  "max":   6.0},
            }
        },
        "valid_categories":     {},
        "duplicate_key_fields": [],
    }


def _write_jsonl(path: Path, records: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")


# ─────────────────────────────────────────────────────────────
# TestFaultCatalogue
# ─────────────────────────────────────────────────────────────

class TestFaultCatalogue:
    def test_clean_present(self):
        assert "clean" in FAULT_SCENARIOS

    def test_clean_is_none(self):
        assert FAULT_SCENARIOS["clean"] is None

    def test_all_faulted_scenarios_have_configs(self):
        for name, cfg in FAULT_SCENARIOS.items():
            if name != "clean":
                assert isinstance(cfg, dict), f"{name} config should be dict"

    def test_fault_names_excludes_clean(self):
        assert "clean" not in _FAULT_NAMES
        assert len(_FAULT_NAMES) == len(FAULT_SCENARIOS) - 1


# ─────────────────────────────────────────────────────────────
# TestScheduleBuilder
# ─────────────────────────────────────────────────────────────

class TestScheduleBuilder:
    def test_schedule_length(self):
        sched = StressTester._build_schedule(20, seed=0)
        assert len(sched) == 20

    def test_schedule_contains_valid_scenarios(self):
        sched = StressTester._build_schedule(30, seed=1)
        for s in sched:
            assert s in FAULT_SCENARIOS

    def test_schedule_has_clean_batches(self):
        sched = StressTester._build_schedule(50, seed=2)
        assert "clean" in sched

    def test_schedule_has_fault_batches(self):
        sched = StressTester._build_schedule(50, seed=3)
        non_clean = [s for s in sched if s != "clean"]
        assert len(non_clean) > 0

    def test_schedule_reproducible(self):
        s1 = StressTester._build_schedule(20, seed=7)
        s2 = StressTester._build_schedule(20, seed=7)
        assert s1 == s2


# ─────────────────────────────────────────────────────────────
# TestBuildPipelineReport
# ─────────────────────────────────────────────────────────────

class TestBuildPipelineReport:
    def _make_state(self):
        return {
            "batch_id": "test_b000",
            "monitor_report": {
                "overall_passed": True,
                "timestamp": "2026-01-01T00:00:00",
                "issue_summary": {"total": 3},
            },
            "fixer_report": {
                "halted": False,
                "summary": {
                    "applied": 2, "skipped_approval": 0,
                    "advisory": 1, "failed": 0,
                },
            },
        }

    def test_batch_id_present(self):
        rpt = _pipeline_report_from_state(self._make_state(), 100, 100)
        assert rpt["batch_id"] == "test_b000"

    def test_source_healed_rows(self):
        rpt = _pipeline_report_from_state(self._make_state(), 100, 98)
        assert rpt["source_rows"] == 100
        assert rpt["healed_rows"] == 98

    def test_summary_keys_present(self):
        rpt = _pipeline_report_from_state(self._make_state(), 100, 100)
        for key in ("issues_detected", "fixes_applied", "fixes_held", "advisories"):
            assert key in rpt["summary"]

    def test_empty_state_no_crash(self):
        rpt = _pipeline_report_from_state({}, 50, 50)
        assert "batch_id" in rpt
        assert "summary" in rpt


# ─────────────────────────────────────────────────────────────
# TestStressTesterInit
# ─────────────────────────────────────────────────────────────

class TestStressTesterInit:
    @pytest.fixture(scope="class")
    def df_and_profile(self):
        return _make_df(), _make_profile()

    def test_default_n_batches(self, df_and_profile):
        df, profile = df_and_profile
        with tempfile.TemporaryDirectory() as tmp:
            st = StressTester(df, profile, n_batches=5, log_dir=tmp)
            assert st._n_batches == 5

    def test_default_batch_sizes(self, df_and_profile):
        df, profile = df_and_profile
        with tempfile.TemporaryDirectory() as tmp:
            st = StressTester(df, profile, n_batches=4, log_dir=tmp)
            assert st._batch_sizes == [50, 100, 200, 500]

    def test_custom_fault_mix(self, df_and_profile):
        df, profile = df_and_profile
        mix = ["clean", "nulls", "clean"]
        with tempfile.TemporaryDirectory() as tmp:
            st = StressTester(df, profile, n_batches=3, fault_mix=mix, log_dir=tmp)
            assert st._fault_mix == mix

    def test_fault_mix_length_mismatch_raises(self, df_and_profile):
        df, profile = df_and_profile
        with tempfile.TemporaryDirectory() as tmp:
            with pytest.raises(ValueError, match="fault_mix length"):
                StressTester(df, profile, n_batches=5, fault_mix=["clean", "nulls"], log_dir=tmp)

    def test_auto_schedule_correct_length(self, df_and_profile):
        df, profile = df_and_profile
        with tempfile.TemporaryDirectory() as tmp:
            st = StressTester(df, profile, n_batches=10, log_dir=tmp)
            assert len(st._fault_mix) == 10


# ─────────────────────────────────────────────────────────────
# TestStressTesterShortRun
# ─────────────────────────────────────────────────────────────

class TestStressTesterShortRun:
    @pytest.fixture(scope="class")
    def run_results(self):
        """Run a 3-batch stress test once and reuse across tests."""
        df      = _make_df()
        profile = _make_profile()
        mix = ["clean", "nulls", "clean"]
        with tempfile.TemporaryDirectory() as tmp:
            st = StressTester(
                df, profile,
                n_batches=3, fault_mix=mix,
                batch_sizes=[80],
                log_dir=tmp, rng_seed=26, verbose=False,
            )
            if not tracemalloc.is_tracing():
                tracemalloc.start()
            results = st.run()
        return results

    def test_result_count(self, run_results):
        assert len(run_results) == 3

    def test_required_keys(self, run_results):
        required = {
            "batch_id", "batch_index", "scenario", "batch_size",
            "issues_before", "issues_after", "health_before", "health_after",
            "passed", "passes", "applied", "latency_s",
            "memory_mb_before", "memory_mb_after", "memory_delta_mb",
            "peak_memory_mb", "timed_out", "audit_written", "error",
        }
        for r in run_results:
            assert required.issubset(r.keys()), f"Missing keys in {r['batch_id']}"

    def test_batch_id_format(self, run_results):
        for r in run_results:
            assert r["batch_id"].startswith("stress_b")

    def test_batch_size(self, run_results):
        for r in run_results:
            assert r["batch_size"] == 80

    def test_scenario_matches_schedule(self, run_results):
        expected = ["clean", "nulls", "clean"]
        for r, exp in zip(run_results, expected):
            assert r["scenario"] == exp

    def test_health_range(self, run_results):
        for r in run_results:
            assert 0.0 <= r["health_before"] <= 1.0
            assert 0.0 <= r["health_after"]  <= 1.0

    def test_latency_positive(self, run_results):
        for r in run_results:
            assert r["latency_s"] > 0

    def test_no_errors(self, run_results):
        for r in run_results:
            assert r["error"] is None, f"Unexpected error: {r['error']}"


# ─────────────────────────────────────────────────────────────
# TestCrashResilience
# ─────────────────────────────────────────────────────────────

class TestCrashResilience:
    """
    Verify that even if the pipeline raises inside _run_batch, the stress
    tester catches it and continues.  We do this by monkey-patching
    run_agent_iterative to raise on the first call.
    """
    @pytest.fixture(scope="class")
    def crash_results(self, monkeypatch=None):
        import src.stress.stress_tester as st_mod
        original = st_mod.__dict__.get("_run_agent_iterative_ref")

        df      = _make_df()
        profile = _make_profile()
        mix = ["nulls", "clean"]
        with tempfile.TemporaryDirectory() as tmp:
            st = StressTester(
                df, profile,
                n_batches=2, fault_mix=mix,
                batch_sizes=[60], log_dir=tmp,
                rng_seed=99, verbose=False,
            )
            # Patch the import inside _run_batch
            import unittest.mock as mock
            with mock.patch(
                "src.evaluation.agent_evaluator.run_agent_iterative",
                side_effect=RuntimeError("simulated crash"),
            ):
                if not tracemalloc.is_tracing():
                    tracemalloc.start()
                results = st.run()
        return results

    def test_result_count_still_correct(self, crash_results):
        assert len(crash_results) == 2

    def test_first_batch_has_error(self, crash_results):
        assert crash_results[0]["error"] is not None
        assert "simulated crash" in crash_results[0]["error"]

    def test_second_batch_ran(self, crash_results):
        # second batch is "clean" — the run must have continued
        assert crash_results[1]["scenario"] == "clean"

    def test_error_batch_health_sentinel(self, crash_results):
        # When error occurs, issues_before/after default to -1
        assert crash_results[0]["issues_before"] == -1


# ─────────────────────────────────────────────────────────────
# TestMemoryTracking
# ─────────────────────────────────────────────────────────────

class TestMemoryTracking:
    @pytest.fixture(scope="class")
    def mem_results(self):
        df, profile = _make_df(), _make_profile()
        with tempfile.TemporaryDirectory() as tmp:
            st = StressTester(
                df, profile,
                n_batches=2, fault_mix=["clean", "nulls"],
                batch_sizes=[50], log_dir=tmp, rng_seed=26, verbose=False,
            )
            if not tracemalloc.is_tracing():
                tracemalloc.start()
            results = st.run()
        return results

    def test_memory_mb_before_non_negative(self, mem_results):
        for r in mem_results:
            assert r["memory_mb_before"] >= 0

    def test_memory_mb_after_non_negative(self, mem_results):
        for r in mem_results:
            assert r["memory_mb_after"] >= 0

    def test_peak_memory_mb_non_negative(self, mem_results):
        for r in mem_results:
            assert r["peak_memory_mb"] >= 0

    def test_memory_delta_is_float(self, mem_results):
        for r in mem_results:
            assert isinstance(r["memory_delta_mb"], float)


# ─────────────────────────────────────────────────────────────
# TestSummaryAggregation
# ─────────────────────────────────────────────────────────────

class TestSummaryAggregation:
    @pytest.fixture(scope="class")
    def summary_and_results(self):
        df, profile = _make_df(), _make_profile()
        mix = ["clean", "nulls", "clean", "outliers", "clean"]
        with tempfile.TemporaryDirectory() as tmp:
            st = StressTester(
                df, profile,
                n_batches=5, fault_mix=mix,
                batch_sizes=[60], log_dir=tmp, rng_seed=26, verbose=False,
            )
            if not tracemalloc.is_tracing():
                tracemalloc.start()
            results = st.run()
        return StressTester.summary(results), results

    def test_total_batches(self, summary_and_results):
        s, _ = summary_and_results
        assert s["total_batches"] == 5

    def test_clean_count(self, summary_and_results):
        s, _ = summary_and_results
        assert s["clean_batches"] == 3

    def test_faulted_count(self, summary_and_results):
        s, _ = summary_and_results
        assert s["faulted_batches"] == 2

    def test_avg_latency_positive(self, summary_and_results):
        s, _ = summary_and_results
        assert s["avg_latency_s"] > 0

    def test_health_after_gte_before_on_faulted(self, summary_and_results):
        s, _ = summary_and_results
        assert s["avg_health_after"] >= s["avg_health_before"]

    def test_all_converged_bool(self, summary_and_results):
        s, _ = summary_and_results
        assert isinstance(s["all_converged"], bool)


# ─────────────────────────────────────────────────────────────
# TestAuditVerifierParsing
# ─────────────────────────────────────────────────────────────

class TestAuditVerifierParsing:
    def test_missing_file_fails(self):
        v   = AuditVerifier("/nonexistent/path/log.jsonl")
        rpt = v.verify()
        assert not rpt["passed"]
        assert any("not found" in e for e in rpt["errors"])

    def test_valid_log_passes(self, tmp_path):
        log = tmp_path / "audit.jsonl"
        records = [
            {"record_type": "pipeline_run", "batch_id": "b000",
             "timestamp": "2026-01-01", "source_rows": 100, "healed_rows": 100,
             "overall_passed": True, "issues_detected": 0, "fixes_applied": 0},
        ]
        _write_jsonl(log, records)
        rpt = AuditVerifier(log).verify(expected_batch_ids=["b000"])
        assert rpt["passed"], rpt["errors"]

    def test_corrupt_line_detected(self, tmp_path):
        log = tmp_path / "audit.jsonl"
        log.write_text('{"record_type": "pipeline_run", "batch_id": "b000", "timestamp": "t", "source_rows": 1, "healed_rows": 1, "overall_passed": true, "issues_detected": 0, "fixes_applied": 0}\nNOT_JSON\n')
        rpt = AuditVerifier(log).verify()
        assert rpt["corrupt_lines"] == 1
        assert not rpt["passed"]

    def test_corrupt_line_in_errors(self, tmp_path):
        log = tmp_path / "audit.jsonl"
        log.write_text("garbage\n")
        rpt = AuditVerifier(log).verify()
        assert any("invalid JSON" in e for e in rpt["errors"])

    def test_empty_log_no_crash(self, tmp_path):
        log = tmp_path / "empty.jsonl"
        log.write_text("")
        rpt = AuditVerifier(log).verify()
        assert rpt["total_lines"] == 0


# ─────────────────────────────────────────────────────────────
# TestAuditCompleteness
# ─────────────────────────────────────────────────────────────

class TestAuditCompleteness:
    def _run_record(self, batch_id: str) -> dict:
        return {
            "record_type": "pipeline_run", "batch_id": batch_id,
            "timestamp": "2026-01-01", "source_rows": 100, "healed_rows": 100,
            "overall_passed": True, "issues_detected": 0, "fixes_applied": 0,
        }

    def test_all_present_passes(self, tmp_path):
        log = tmp_path / "audit.jsonl"
        _write_jsonl(log, [self._run_record("b000"), self._run_record("b001")])
        rpt = AuditVerifier(log).verify(expected_batch_ids=["b000", "b001"])
        assert rpt["passed"]
        assert rpt["missing_batches"] == []

    def test_missing_batch_fails(self, tmp_path):
        log = tmp_path / "audit.jsonl"
        _write_jsonl(log, [self._run_record("b000")])
        rpt = AuditVerifier(log).verify(expected_batch_ids=["b000", "b001"])
        assert not rpt["passed"]
        assert "b001" in rpt["missing_batches"]

    def test_duplicate_run_fails(self, tmp_path):
        log = tmp_path / "audit.jsonl"
        _write_jsonl(log, [self._run_record("b000"), self._run_record("b000")])
        rpt = AuditVerifier(log).verify(expected_batch_ids=["b000"])
        assert not rpt["passed"]
        assert "b000" in rpt["duplicate_runs"]

    def test_no_expected_ids_no_completeness_check(self, tmp_path):
        log = tmp_path / "audit.jsonl"
        _write_jsonl(log, [self._run_record("b000")])
        rpt = AuditVerifier(log).verify()   # no expected_batch_ids
        assert rpt["missing_batches"] == []

    def test_extra_batch_is_warning_not_error(self, tmp_path):
        log = tmp_path / "audit.jsonl"
        _write_jsonl(log, [self._run_record("b000"), self._run_record("extra")])
        rpt = AuditVerifier(log).verify(expected_batch_ids=["b000"])
        assert "extra" in rpt["extra_batches"]
        # warnings only, not errors — should still pass
        assert rpt["passed"]


# ─────────────────────────────────────────────────────────────
# TestAuditSchemaCheck
# ─────────────────────────────────────────────────────────────

class TestAuditSchemaCheck:
    def test_missing_field_in_pipeline_run(self, tmp_path):
        log = tmp_path / "audit.jsonl"
        # Deliberately omit "overall_passed"
        rec = {
            "record_type": "pipeline_run", "batch_id": "b000",
            "timestamp": "t", "source_rows": 1, "healed_rows": 1,
            "issues_detected": 0, "fixes_applied": 0,
            # deliberately omitting "overall_passed" to trigger schema error
        }
        _write_jsonl(log, [rec])
        rpt = AuditVerifier(log).verify(expected_batch_ids=["b000"])
        assert not rpt["passed"]
        assert any("overall_passed" in e for e in rpt["errors"])

    def test_valid_diagnosis_record_no_error(self, tmp_path):
        log = tmp_path / "audit.jsonl"
        run_rec = {
            "record_type": "pipeline_run", "batch_id": "b000",
            "timestamp": "t", "source_rows": 1, "healed_rows": 1,
            "overall_passed": True, "issues_detected": 0, "fixes_applied": 0,
        }
        diag_rec = {
            "record_type": "diagnosis", "batch_id": "b000",
            "timestamp": "t", "issue_type": "null_values",
            "fix_strategy": "fill_median", "confidence": 0.9,
        }
        _write_jsonl(log, [run_rec, diag_rec])
        rpt = AuditVerifier(log).verify(expected_batch_ids=["b000"])
        assert rpt["passed"], rpt["errors"]

    def test_missing_field_in_diagnosis(self, tmp_path):
        log = tmp_path / "audit.jsonl"
        diag_rec = {
            "record_type": "diagnosis", "batch_id": "b000",
            "timestamp": "t", "issue_type": "null_values",
            # missing fix_strategy and confidence
        }
        _write_jsonl(log, [diag_rec])
        rpt = AuditVerifier(log).verify()
        assert not rpt["passed"]

    def test_unknown_record_type_is_warning(self, tmp_path):
        log = tmp_path / "audit.jsonl"
        rec = {"record_type": "mystery", "batch_id": "b000"}
        _write_jsonl(log, [rec])
        rpt = AuditVerifier(log).verify()
        assert any("mystery" in w for w in rpt["warnings"])
        # unknown type alone is not a hard error
        assert rpt["passed"]

    def test_record_counts_correct(self, tmp_path):
        log = tmp_path / "audit.jsonl"
        records = [
            {"record_type": "pipeline_run", "batch_id": "b000",
             "timestamp": "t", "source_rows": 1, "healed_rows": 1,
             "overall_passed": True, "issues_detected": 0, "fixes_applied": 0},
            {"record_type": "pipeline_run", "batch_id": "b001",
             "timestamp": "t", "source_rows": 1, "healed_rows": 1,
             "overall_passed": True, "issues_detected": 0, "fixes_applied": 0},
            {"record_type": "diagnosis", "batch_id": "b000",
             "timestamp": "t", "issue_type": "x",
             "fix_strategy": "y", "confidence": 0.8},
        ]
        _write_jsonl(log, records)
        rpt = AuditVerifier(log).verify()
        assert rpt["record_counts"].get("pipeline_run") == 2
        assert rpt["record_counts"].get("diagnosis") == 1


# ─────────────────────────────────────────────────────────────
# TestAuditStats
# ─────────────────────────────────────────────────────────────

class TestAuditStats:
    def _log_with_runs(self, tmp_path: Path, n: int) -> Path:
        log = tmp_path / "audit.jsonl"
        records = []
        for i in range(n):
            records.append({
                "record_type": "pipeline_run",
                "batch_id": f"b{i:03d}",
                "timestamp": "t",
                "source_rows": 100,
                "healed_rows": 100,
                "overall_passed": True,
                "issues_detected": 0,
                "fixes_applied": i,
            })
        _write_jsonl(log, records)
        return log

    def test_n_runs(self, tmp_path):
        log = self._log_with_runs(tmp_path, 4)
        rpt = AuditVerifier(log).verify()
        assert rpt["stats"]["n_runs"] == 4

    def test_total_fixes(self, tmp_path):
        log = self._log_with_runs(tmp_path, 4)   # fixes: 0+1+2+3 = 6
        rpt = AuditVerifier(log).verify()
        assert rpt["stats"]["total_fixes_applied"] == 6

    def test_avg_fixes(self, tmp_path):
        log = self._log_with_runs(tmp_path, 4)   # avg = 6/4 = 1.5
        rpt = AuditVerifier(log).verify()
        assert rpt["stats"]["avg_fixes_per_run"] == 1.5

    def test_all_passed_true(self, tmp_path):
        log = self._log_with_runs(tmp_path, 3)
        rpt = AuditVerifier(log).verify()
        assert rpt["stats"]["all_passed"] is True


# ─────────────────────────────────────────────────────────────
# TestAuditVerifierPrint
# ─────────────────────────────────────────────────────────────

class TestAuditVerifierPrint:
    def test_print_report_no_crash_on_pass(self, tmp_path, capsys):
        log = tmp_path / "audit.jsonl"
        _write_jsonl(log, [{
            "record_type": "pipeline_run", "batch_id": "b0",
            "timestamp": "t", "source_rows": 50, "healed_rows": 50,
            "overall_passed": True, "issues_detected": 1, "fixes_applied": 1,
        }])
        rpt = AuditVerifier(log).verify(expected_batch_ids=["b0"])
        AuditVerifier.print_report(rpt)
        captured = capsys.readouterr()
        assert "PASSED" in captured.out

    def test_print_report_no_crash_on_fail(self, tmp_path, capsys):
        rpt = AuditVerifier("/nonexistent/path.jsonl").verify()
        AuditVerifier.print_report(rpt)
        captured = capsys.readouterr()
        assert "FAILED" in captured.out

    def test_print_report_shows_record_counts(self, tmp_path, capsys):
        log = tmp_path / "audit.jsonl"
        _write_jsonl(log, [{
            "record_type": "pipeline_run", "batch_id": "b0",
            "timestamp": "t", "source_rows": 50, "healed_rows": 50,
            "overall_passed": True, "issues_detected": 1, "fixes_applied": 1,
        }])
        rpt = AuditVerifier(log).verify(expected_batch_ids=["b0"])
        AuditVerifier.print_report(rpt)
        captured = capsys.readouterr()
        assert "PASSED" in captured.out

    def test_print_report_no_crash_on_fail(self, tmp_path, capsys):
        rpt = AuditVerifier("/nonexistent/path.jsonl").verify()
        AuditVerifier.print_report(rpt)
        captured = capsys.readouterr()
        assert "FAILED" in captured.out

    def test_print_report_shows_record_counts(self, tmp_path, capsys):
        log = tmp_path / "audit.jsonl"
        _write_jsonl(log, [{
            "record_type": "pipeline_run", "batch_id": "b0",
            "timestamp": "t", "source_rows": 50, "healed_rows": 50,
            "overall_passed": True, "issues_detected": 0, "fixes_applied": 0,
        }])
        rpt = AuditVerifier(log).verify()
        AuditVerifier.print_report(rpt)
        captured = capsys.readouterr()
        assert "pipeline_run" in captured.out
