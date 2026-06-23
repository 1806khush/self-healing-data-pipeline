"""
src/utils/audit_logger.py

Structured JSON audit log for the Self-Healing Data Pipeline.

Every pipeline run appends three categories of records to a single JSONL file
(one JSON object per line — easy to grep, stream, or load into pandas):

  record_type = "pipeline_run"  — one per run()  call
  record_type = "diagnosis"     — one per diagnosis (issue × fix pair)
  record_type = "repair"        — one per repair attempt

Design principles
─────────────────
• Append-only: existing log lines are never modified or deleted.
• JSONL: human-readable, trivially parseable, no lock required for reads.
• Typed: every record has a fixed schema; unknown keys are accepted but ignored.
• Queryable: AuditLogger.query() returns a filtered list; no external deps.
• Safe: log failures never crash the pipeline (warn to stderr, continue).

Usage
─────
    from src.utils.audit_logger import AuditLogger

    logger = AuditLogger(log_dir="logs")
    logger.log_run(pipeline_report)          # call after pipeline.run()
    logger.log_diagnoses(diagnosis_report)   # call with diagnoser output
    logger.log_repairs(repair_report)        # call with fixer output

    records = logger.query(held_only=True)
    stats   = logger.summary()
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


# ─────────────────────────────────────────────
# Record schemas (for documentation / type hints)
# ─────────────────────────────────────────────

# pipeline_run record keys:
#   record_type, batch_id, timestamp, source_rows, healed_rows,
#   overall_passed, halted, issues_detected, fixes_applied,
#   fixes_held, advisories, fixes_failed, rows_dropped

# diagnosis record keys:
#   record_type, batch_id, timestamp, detector, issue_type,
#   column, severity, pct_affected, fix_strategy, confidence,
#   requires_approval, confidence_reasoning

# repair record keys:
#   record_type, batch_id, timestamp, fix_strategy, column,
#   status, rows_affected, confidence, error


class AuditLogger:
    """
    Append-only JSONL audit logger for pipeline runs.

    Args:
        log_dir:  Directory where audit_log.jsonl will be written.
                  Created automatically if it does not exist.
        filename: Name of the log file (default: audit_log.jsonl).
    """

    def __init__(
        self,
        log_dir: str | Path = "logs",
        filename: str = "audit_log.jsonl",
    ) -> None:
        self.log_dir  = Path(log_dir)
        self.log_path = self.log_dir / filename
        self.log_dir.mkdir(parents=True, exist_ok=True)

    # ─────────────────────────────────────────────
    # Write helpers
    # ─────────────────────────────────────────────

    def _append(self, record: dict) -> None:
        """Append a single JSON record to the log file."""
        try:
            with self.log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, default=str) + "\n")
        except Exception as exc:  # pragma: no cover
            print(f"[AuditLogger] WARNING: could not write log: {exc}", file=sys.stderr)

    def _now(self) -> str:
        return datetime.now(timezone.utc).isoformat()

    # ─────────────────────────────────────────────
    # Public write API
    # ─────────────────────────────────────────────

    def log_run(self, pipeline_report: dict) -> None:
        """
        Log a pipeline_run record from the output of pipeline.run().

        Args:
            pipeline_report: The dict returned by pipeline.run() (second element
                             of the (healed_df, report) tuple).
        """
        s = pipeline_report.get("summary", {})
        record = {
            "record_type":    "pipeline_run",
            "batch_id":       pipeline_report.get("batch_id"),
            "timestamp":      pipeline_report.get("timestamp", self._now()),
            "source_rows":    pipeline_report.get("source_rows"),
            "healed_rows":    pipeline_report.get("healed_rows"),
            "overall_passed": pipeline_report.get("overall_passed"),
            "halted":         pipeline_report.get("halted"),
            "issues_detected": s.get("issues_detected"),
            "fixes_applied":   s.get("fixes_applied"),
            "fixes_held":      s.get("fixes_held"),
            "advisories":      s.get("advisories"),
            "fixes_failed":    s.get("fixes_failed"),
            "rows_dropped":    s.get("rows_dropped"),
        }
        self._append(record)

    def log_diagnoses(self, diagnosis_report: dict) -> None:
        """
        Log one diagnosis record per issue from diagnoser.diagnose() output.

        Args:
            diagnosis_report: The dict returned by diagnoser.diagnose() — must
                              contain keys 'batch_id', 'timestamp', 'diagnoses'.
        """
        batch_id  = diagnosis_report.get("batch_id")
        timestamp = diagnosis_report.get("timestamp", self._now())

        for d in diagnosis_report.get("diagnoses", []):
            record = {
                "record_type":          "diagnosis",
                "batch_id":             batch_id,
                "timestamp":            timestamp,
                "detector":             d.get("detector"),
                "issue_type":           d.get("issue_type"),
                "column":               d.get("column"),
                "severity":             d.get("severity"),
                "pct_affected":         d.get("pct_affected"),
                "fix_strategy":         d.get("fix_strategy"),
                "confidence":           d.get("confidence"),
                "requires_approval":    d.get("requires_approval"),
                "confidence_reasoning": d.get("confidence_reasoning"),
            }
            self._append(record)

    def log_repairs(self, repair_report: dict) -> None:
        """
        Log one repair record per attempted fix from fixer.fix() output.

        Args:
            repair_report: The dict returned by fixer.fix() (second element
                           of the (healed_df, report) tuple).
        """
        batch_id  = repair_report.get("batch_id")
        timestamp = repair_report.get("timestamp", self._now())

        for r in repair_report.get("repairs", []):
            record = {
                "record_type":   "repair",
                "batch_id":      batch_id,
                "timestamp":     timestamp,
                "fix_strategy":  r.get("fix_strategy"),
                "column":        r.get("column"),
                "status":        r.get("status"),
                "rows_affected": r.get("rows_affected"),
                "confidence":    r.get("confidence"),
                "error":         r.get("error"),
            }
            self._append(record)

    def log_all(
        self,
        pipeline_report: dict,
        diagnosis_report: dict,
        repair_report: dict,
    ) -> None:
        """
        Convenience: log all three record types in one call.
        Call this immediately after pipeline.run() completes.
        """
        self.log_run(pipeline_report)
        self.log_diagnoses(diagnosis_report)
        self.log_repairs(repair_report)

    # ─────────────────────────────────────────────
    # Read API
    # ─────────────────────────────────────────────

    def read_all(self) -> list[dict]:
        """
        Return all records from the log file as a list of dicts.
        Returns [] if the file does not exist yet.
        """
        if not self.log_path.exists():
            return []
        records = []
        with self.log_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        records.append(json.loads(line))
                    except json.JSONDecodeError:  # pragma: no cover
                        pass
        return records

    def query(
        self,
        record_type: str | None = None,
        batch_id:    str | None = None,
        detector:    str | None = None,
        fix_strategy: str | None = None,
        severity:    str | None = None,
        held_only:   bool = False,
    ) -> list[dict]:
        """
        Filter log records by one or more criteria.

        Args:
            record_type:  "pipeline_run" | "diagnosis" | "repair" | None (all)
            batch_id:     Exact batch_id match (or None for all)
            detector:     Filter diagnosis/repair records by detector name
            fix_strategy: Filter by fix strategy name
            severity:     Filter diagnosis records by severity
            held_only:    If True, return only diagnosis records where
                          requires_approval is True

        Returns:
            List of matching record dicts (in log order).
        """
        records = self.read_all()

        if record_type is not None:
            records = [r for r in records if r.get("record_type") == record_type]
        if batch_id is not None:
            records = [r for r in records if r.get("batch_id") == batch_id]
        if detector is not None:
            records = [r for r in records if r.get("detector") == detector]
        if fix_strategy is not None:
            records = [r for r in records if r.get("fix_strategy") == fix_strategy]
        if severity is not None:
            records = [r for r in records if r.get("severity") == severity]
        if held_only:
            records = [r for r in records if r.get("requires_approval") is True]

        return records

    # ─────────────────────────────────────────────
    # Aggregation
    # ─────────────────────────────────────────────

    def summary(self) -> dict:
        """
        Return aggregated statistics across all logged pipeline runs.

        Returns:
            dict with keys:
              total_runs, total_issues, total_fixes_applied,
              total_fixes_held, total_advisories, total_rows_processed,
              held_by_strategy   {strategy: count},
              held_by_detector   {detector: count},
              severity_counts    {severity: count},
              mean_confidence    float | None,
        """
        runs      = self.query(record_type="pipeline_run")
        diagnoses = self.query(record_type="diagnosis")

        total_runs             = len(runs)
        total_issues           = sum(r.get("issues_detected", 0) or 0 for r in runs)
        total_fixes_applied    = sum(r.get("fixes_applied",   0) or 0 for r in runs)
        total_fixes_held       = sum(r.get("fixes_held",      0) or 0 for r in runs)
        total_advisories       = sum(r.get("advisories",      0) or 0 for r in runs)
        total_rows_processed   = sum(r.get("source_rows",     0) or 0 for r in runs)

        held_diags = [d for d in diagnoses if d.get("requires_approval")]
        held_by_strategy: dict[str, int] = {}
        held_by_detector: dict[str, int] = {}
        for d in held_diags:
            s = d.get("fix_strategy", "unknown")
            det = d.get("detector", "unknown")
            held_by_strategy[s]   = held_by_strategy.get(s, 0) + 1
            held_by_detector[det] = held_by_detector.get(det, 0) + 1

        severity_counts: dict[str, int] = {}
        for d in diagnoses:
            sev = d.get("severity", "unknown")
            severity_counts[sev] = severity_counts.get(sev, 0) + 1

        confidences = [
            d["confidence"]
            for d in diagnoses
            if d.get("confidence") is not None
        ]
        mean_conf = round(sum(confidences) / len(confidences), 4) if confidences else None

        return {
            "total_runs":           total_runs,
            "total_issues":         total_issues,
            "total_fixes_applied":  total_fixes_applied,
            "total_fixes_held":     total_fixes_held,
            "total_advisories":     total_advisories,
            "total_rows_processed": total_rows_processed,
            "held_by_strategy":     held_by_strategy,
            "held_by_detector":     held_by_detector,
            "severity_counts":      severity_counts,
            "mean_confidence":      mean_conf,
        }

    # ─────────────────────────────────────────────
    # Utilities
    # ─────────────────────────────────────────────

    def clear(self) -> None:
        """Delete the log file (useful in tests). Creates an empty file."""
        if self.log_path.exists():
            self.log_path.unlink()

    def record_count(self) -> int:
        """Return the number of records in the log."""
        return len(self.read_all())

    def batch_ids(self) -> list[str]:
        """Return the unique batch IDs seen in the log, in order of first appearance."""
        seen: list[str] = []
        seen_set: set[str] = set()
        for r in self.read_all():
            bid = r.get("batch_id")
            if bid and bid not in seen_set:
                seen.append(bid)
                seen_set.add(bid)
        return seen
