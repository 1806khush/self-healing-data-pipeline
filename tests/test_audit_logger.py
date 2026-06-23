"""
tests/test_audit_logger.py

Day 11 — tests for AuditLogger.

Covers:
  - Log file created on first write
  - JSONL format: one valid JSON object per line
  - All three record types written with correct schemas
  - Append behaviour: multiple runs accumulate
  - query() filters: record_type, batch_id, detector, fix_strategy, severity, held_only
  - summary() aggregation across multiple runs
  - clear() wipes the file
  - record_count() and batch_ids() helpers
  - log_all() convenience method
  - Safe read on missing file returns []
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest

from src.utils.audit_logger import AuditLogger


# ─────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────

@pytest.fixture
def tmp_logger(tmp_path):
    """AuditLogger writing to a fresh temp directory."""
    return AuditLogger(log_dir=tmp_path)


def _make_pipeline_report(
    batch_id: str = "b1",
    issues: int = 5,
    applied: int = 4,
    held: int = 1,
    advisory: int = 2,
    failed: int = 0,
    source_rows: int = 1000,
    healed_rows: int = 990,
    passed: bool = True,
    halted: bool = False,
) -> dict:
    return {
        "batch_id":       batch_id,
        "timestamp":      "2026-06-01T00:00:00+00:00",
        "source_rows":    source_rows,
        "healed_rows":    healed_rows,
        "overall_passed": passed,
        "halted":         halted,
        "summary": {
            "issues_detected": issues,
            "fixes_applied":   applied,
            "fixes_held":      held,
            "advisories":      advisory,
            "fixes_failed":    failed,
            "rows_dropped":    0,
            "columns_repaired": [],
        },
    }


def _make_diagnosis_report(
    batch_id: str = "b1",
    diagnoses: list[dict] | None = None,
) -> dict:
    if diagnoses is None:
        diagnoses = [
            {
                "detector":             "null_detection",
                "issue_type":           "null_rate_exceeded",
                "column":               "fare_amount",
                "severity":             "high",
                "pct_affected":         8.0,
                "fix_strategy":         "impute_median",
                "confidence":           0.89,
                "requires_approval":    False,
                "confidence_reasoning": "base=0.84 +0.02 +0.01 +0.02 = 0.89",
            },
            {
                "detector":             "outlier_detection",
                "issue_type":           "below_minimum",
                "column":               "fare_amount",
                "severity":             "medium",
                "pct_affected":         2.0,
                "fix_strategy":         "clamp_to_min",
                "confidence":           0.76,
                "requires_approval":    True,
                "confidence_reasoning": "base=0.78 -0.02 = 0.76  HELD",
            },
        ]
    return {
        "batch_id":  batch_id,
        "timestamp": "2026-06-01T00:00:00+00:00",
        "diagnoses": diagnoses,
    }


def _make_repair_report(
    batch_id: str = "b1",
    repairs: list[dict] | None = None,
) -> dict:
    if repairs is None:
        repairs = [
            {
                "fix_strategy": "impute_median",
                "column":       "fare_amount",
                "status":       "applied",
                "rows_affected": 400,
                "confidence":   0.89,
                "error":        None,
            },
            {
                "fix_strategy": "clamp_to_min",
                "column":       "fare_amount",
                "status":       "skipped_approval",
                "rows_affected": 100,
                "confidence":   0.76,
                "error":        None,
            },
        ]
    return {
        "batch_id":  batch_id,
        "timestamp": "2026-06-01T00:00:00+00:00",
        "repairs":   repairs,
        "halted":    False,
        "summary":   {},
    }


# ─────────────────────────────────────────────
# File creation & JSONL format
# ─────────────────────────────────────────────

class TestFileCreation:

    def test_log_file_created_on_first_write(self, tmp_logger):
        assert not tmp_logger.log_path.exists()
        tmp_logger.log_run(_make_pipeline_report())
        assert tmp_logger.log_path.exists()

    def test_missing_file_read_returns_empty(self, tmp_logger):
        assert tmp_logger.read_all() == []

    def test_jsonl_each_line_valid_json(self, tmp_logger):
        tmp_logger.log_run(_make_pipeline_report())
        tmp_logger.log_diagnoses(_make_diagnosis_report())
        with tmp_logger.log_path.open() as f:
            lines = [l.strip() for l in f if l.strip()]
        assert len(lines) == 3  # 1 run + 2 diagnoses
        for line in lines:
            parsed = json.loads(line)
            assert isinstance(parsed, dict)

    def test_no_trailing_garbage(self, tmp_logger):
        tmp_logger.log_run(_make_pipeline_report())
        with tmp_logger.log_path.open() as f:
            content = f.read()
        # Every non-empty line must end with a newline (last char of file is \n)
        assert content.endswith("\n")


# ─────────────────────────────────────────────
# Record schemas
# ─────────────────────────────────────────────

class TestPipelineRunRecord:

    def test_record_type_is_pipeline_run(self, tmp_logger):
        tmp_logger.log_run(_make_pipeline_report())
        rec = tmp_logger.read_all()[0]
        assert rec["record_type"] == "pipeline_run"

    def test_required_fields_present(self, tmp_logger):
        tmp_logger.log_run(_make_pipeline_report())
        rec = tmp_logger.read_all()[0]
        for field in ("batch_id", "timestamp", "source_rows", "healed_rows",
                      "overall_passed", "halted", "issues_detected",
                      "fixes_applied", "fixes_held", "advisories",
                      "fixes_failed", "rows_dropped"):
            assert field in rec, f"Missing field: {field}"

    def test_values_correct(self, tmp_logger):
        tmp_logger.log_run(_make_pipeline_report(
            batch_id="test_batch", issues=7, applied=5, held=2,
            source_rows=5000, healed_rows=4900,
        ))
        rec = tmp_logger.read_all()[0]
        assert rec["batch_id"]        == "test_batch"
        assert rec["issues_detected"] == 7
        assert rec["fixes_applied"]   == 5
        assert rec["fixes_held"]      == 2
        assert rec["source_rows"]     == 5000
        assert rec["healed_rows"]     == 4900


class TestDiagnosisRecord:

    def test_record_type_is_diagnosis(self, tmp_logger):
        tmp_logger.log_diagnoses(_make_diagnosis_report())
        recs = tmp_logger.query(record_type="diagnosis")
        assert all(r["record_type"] == "diagnosis" for r in recs)

    def test_one_record_per_diagnosis(self, tmp_logger):
        tmp_logger.log_diagnoses(_make_diagnosis_report())
        assert len(tmp_logger.query(record_type="diagnosis")) == 2

    def test_diagnosis_fields_present(self, tmp_logger):
        tmp_logger.log_diagnoses(_make_diagnosis_report())
        rec = tmp_logger.query(record_type="diagnosis")[0]
        for field in ("batch_id", "detector", "issue_type", "column",
                      "severity", "pct_affected", "fix_strategy",
                      "confidence", "requires_approval", "confidence_reasoning"):
            assert field in rec, f"Missing: {field}"

    def test_requires_approval_preserved(self, tmp_logger):
        tmp_logger.log_diagnoses(_make_diagnosis_report())
        recs = tmp_logger.query(record_type="diagnosis")
        approval_vals = {r["fix_strategy"]: r["requires_approval"] for r in recs}
        assert approval_vals["impute_median"] is False
        assert approval_vals["clamp_to_min"] is True


class TestRepairRecord:

    def test_record_type_is_repair(self, tmp_logger):
        tmp_logger.log_repairs(_make_repair_report())
        recs = tmp_logger.query(record_type="repair")
        assert all(r["record_type"] == "repair" for r in recs)

    def test_one_record_per_repair(self, tmp_logger):
        tmp_logger.log_repairs(_make_repair_report())
        assert len(tmp_logger.query(record_type="repair")) == 2

    def test_repair_fields_present(self, tmp_logger):
        tmp_logger.log_repairs(_make_repair_report())
        rec = tmp_logger.query(record_type="repair")[0]
        for field in ("batch_id", "fix_strategy", "column", "status",
                      "rows_affected", "confidence"):
            assert field in rec, f"Missing: {field}"


# ─────────────────────────────────────────────
# Append behaviour
# ─────────────────────────────────────────────

class TestAppend:

    def test_multiple_runs_accumulate(self, tmp_logger):
        for i in range(3):
            tmp_logger.log_run(_make_pipeline_report(batch_id=f"run_{i}"))
        assert tmp_logger.record_count() == 3

    def test_append_does_not_overwrite(self, tmp_logger):
        tmp_logger.log_run(_make_pipeline_report(batch_id="first"))
        tmp_logger.log_run(_make_pipeline_report(batch_id="second"))
        bids = [r["batch_id"] for r in tmp_logger.read_all()]
        assert "first"  in bids
        assert "second" in bids

    def test_log_all_writes_three_record_types(self, tmp_logger):
        tmp_logger.log_all(
            _make_pipeline_report(),
            _make_diagnosis_report(),
            _make_repair_report(),
        )
        types = {r["record_type"] for r in tmp_logger.read_all()}
        assert types == {"pipeline_run", "diagnosis", "repair"}


# ─────────────────────────────────────────────
# query() filters
# ─────────────────────────────────────────────

class TestQuery:

    @pytest.fixture(autouse=True)
    def populate(self, tmp_logger):
        """Write two full runs into the log."""
        self.logger = tmp_logger
        for i in range(2):
            bid = f"batch_{i}"
            tmp_logger.log_all(
                _make_pipeline_report(batch_id=bid),
                _make_diagnosis_report(batch_id=bid),
                _make_repair_report(batch_id=bid),
            )

    def test_filter_by_record_type(self):
        runs = self.logger.query(record_type="pipeline_run")
        assert all(r["record_type"] == "pipeline_run" for r in runs)
        assert len(runs) == 2

    def test_filter_by_batch_id(self):
        recs = self.logger.query(batch_id="batch_0")
        assert all(r["batch_id"] == "batch_0" for r in recs)
        # 1 run + 2 diagnoses + 2 repairs = 5
        assert len(recs) == 5

    def test_filter_by_detector(self):
        recs = self.logger.query(detector="outlier_detection")
        assert all(r.get("detector") == "outlier_detection" for r in recs)

    def test_filter_by_fix_strategy(self):
        recs = self.logger.query(fix_strategy="impute_median")
        assert all(r.get("fix_strategy") == "impute_median" for r in recs)

    def test_filter_by_severity(self):
        recs = self.logger.query(severity="high")
        assert all(r.get("severity") == "high" for r in recs)

    def test_held_only(self):
        recs = self.logger.query(held_only=True)
        assert all(r.get("requires_approval") is True for r in recs)
        assert len(recs) == 2  # 1 held per run × 2 runs

    def test_combined_filter(self):
        recs = self.logger.query(
            batch_id="batch_1",
            record_type="diagnosis",
            held_only=True,
        )
        assert len(recs) == 1
        assert recs[0]["batch_id"]          == "batch_1"
        assert recs[0]["record_type"]       == "diagnosis"
        assert recs[0]["requires_approval"] is True

    def test_no_match_returns_empty(self):
        assert self.logger.query(batch_id="nonexistent") == []

    def test_all_records_returned_when_no_filters(self):
        all_recs = self.logger.query()
        # 2 runs × (1 run_record + 2 diagnoses + 2 repairs) = 10
        assert len(all_recs) == 10


# ─────────────────────────────────────────────
# summary()
# ─────────────────────────────────────────────

class TestSummary:

    def test_summary_keys_present(self, tmp_logger):
        tmp_logger.log_all(
            _make_pipeline_report(),
            _make_diagnosis_report(),
            _make_repair_report(),
        )
        s = tmp_logger.summary()
        for key in ("total_runs", "total_issues", "total_fixes_applied",
                    "total_fixes_held", "total_advisories",
                    "total_rows_processed", "held_by_strategy",
                    "held_by_detector", "severity_counts", "mean_confidence"):
            assert key in s, f"Missing key: {key}"

    def test_summary_counts_correct(self, tmp_logger):
        for _ in range(3):
            tmp_logger.log_all(
                _make_pipeline_report(issues=5, applied=4, held=1, source_rows=1000),
                _make_diagnosis_report(),
                _make_repair_report(),
            )
        s = tmp_logger.summary()
        assert s["total_runs"]          == 3
        assert s["total_issues"]        == 15
        assert s["total_fixes_applied"] == 12
        assert s["total_fixes_held"]    == 3
        assert s["total_rows_processed"] == 3000

    def test_held_by_strategy(self, tmp_logger):
        tmp_logger.log_all(
            _make_pipeline_report(),
            _make_diagnosis_report(),
            _make_repair_report(),
        )
        s = tmp_logger.summary()
        assert "clamp_to_min" in s["held_by_strategy"]
        assert s["held_by_strategy"]["clamp_to_min"] == 1

    def test_held_by_detector(self, tmp_logger):
        tmp_logger.log_all(
            _make_pipeline_report(),
            _make_diagnosis_report(),
            _make_repair_report(),
        )
        s = tmp_logger.summary()
        assert "outlier_detection" in s["held_by_detector"]

    def test_mean_confidence(self, tmp_logger):
        tmp_logger.log_diagnoses(_make_diagnosis_report())
        s = tmp_logger.summary()
        # (0.89 + 0.76) / 2 = 0.825
        assert abs(s["mean_confidence"] - 0.8250) < 0.001

    def test_empty_log_summary(self, tmp_logger):
        s = tmp_logger.summary()
        assert s["total_runs"]     == 0
        assert s["mean_confidence"] is None


# ─────────────────────────────────────────────
# Utilities
# ─────────────────────────────────────────────

class TestUtilities:

    def test_clear_removes_file(self, tmp_logger):
        tmp_logger.log_run(_make_pipeline_report())
        tmp_logger.clear()
        assert not tmp_logger.log_path.exists()

    def test_record_count_zero_on_empty(self, tmp_logger):
        assert tmp_logger.record_count() == 0

    def test_record_count_correct(self, tmp_logger):
        tmp_logger.log_run(_make_pipeline_report())
        tmp_logger.log_diagnoses(_make_diagnosis_report())
        # 1 run + 2 diagnoses
        assert tmp_logger.record_count() == 3

    def test_batch_ids_in_order(self, tmp_logger):
        for bid in ["alpha", "beta", "gamma"]:
            tmp_logger.log_run(_make_pipeline_report(batch_id=bid))
        assert tmp_logger.batch_ids() == ["alpha", "beta", "gamma"]

    def test_batch_ids_unique(self, tmp_logger):
        tmp_logger.log_run(_make_pipeline_report(batch_id="dup"))
        tmp_logger.log_run(_make_pipeline_report(batch_id="dup"))
        assert tmp_logger.batch_ids() == ["dup"]

    def test_different_log_files_independent(self, tmp_path):
        a = AuditLogger(log_dir=tmp_path, filename="a.jsonl")
        b = AuditLogger(log_dir=tmp_path, filename="b.jsonl")
        a.log_run(_make_pipeline_report(batch_id="in_a"))
        assert b.record_count() == 0
        assert a.record_count() == 1
