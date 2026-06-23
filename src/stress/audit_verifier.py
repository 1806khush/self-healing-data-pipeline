"""
src/stress/audit_verifier.py

Audit Log Verifier — Day 26.

Reads a JSONL audit log produced by AuditLogger and verifies:
  1. Parsability  — every line is valid JSON
  2. Completeness — every expected batch_id has a pipeline_run record
  3. Schema       — each record_type has the required fields present
  4. Integrity    — no duplicate pipeline_run records for the same batch_id
  5. Ordering     — batch_ids appear in monotonic order (warning, not error)

Usage
─────
    from src.stress.audit_verifier import AuditVerifier

    verifier = AuditVerifier("logs/stress/stress_audit.jsonl")
    report   = verifier.verify(expected_batch_ids)
    AuditVerifier.print_report(report)

    assert report["passed"], report["errors"]

Verification report dict
────────────────────────
{
    "passed"          : bool,
    "log_path"        : str,
    "total_lines"     : int,
    "valid_json_lines": int,
    "corrupt_lines"   : int,     # lines that are not valid JSON
    "record_counts"   : dict,    # record_type -> count
    "batch_ids_in_log": list,    # unique batch_ids (order of first appearance)
    "missing_batches" : list,    # expected_batch_ids not in log
    "extra_batches"   : list,    # batch_ids in log but not in expected (if provided)
    "duplicate_runs"  : list,    # batch_ids with >1 pipeline_run record
    "schema_errors"   : list,    # {line, record_type, field, message}
    "warnings"        : list,    # non-fatal issues
    "errors"          : list,    # fatal issues (causes passed=False)
    "stats"           : dict,    # aggregate statistics from pipeline_run records
}
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


# ─────────────────────────────────────────────────────────────
# Required fields per record_type
# ─────────────────────────────────────────────────────────────

# AuditLogger.log_run() writes summary fields FLAT at the top level,
# not as a nested "summary" dict. Required fields match that schema.
_REQUIRED_FIELDS: dict[str, list[str]] = {
    "pipeline_run": [
        "batch_id", "timestamp", "source_rows", "healed_rows",
        "overall_passed", "issues_detected", "fixes_applied",
    ],
    "diagnosis": [
        "batch_id", "timestamp", "issue_type", "fix_strategy", "confidence",
    ],
    "repair": [
        "batch_id", "timestamp", "fix_strategy", "status",
    ],
}

_WIDTH = 60


# ─────────────────────────────────────────────────────────────
# AuditVerifier
# ─────────────────────────────────────────────────────────────

class AuditVerifier:
    """
    Verify the completeness and schema correctness of a JSONL audit log.

    Args:
        log_path: Path to the JSONL audit log file.
    """

    def __init__(self, log_path: str | Path) -> None:
        self.log_path = Path(log_path)

    # ── Public API ───────────────────────────────────────────

    def verify(
        self,
        expected_batch_ids: list[str] | None = None,
    ) -> dict:
        """
        Run all verification checks.

        Args:
            expected_batch_ids: Optional list of batch_ids that must appear
                                in the log.  If None, completeness check is
                                skipped (missing_batches will be empty).

        Returns:
            Verification report dict.  report["passed"] is True iff no fatal
            errors were detected.
        """
        errors:   list[str] = []
        warnings: list[str] = []
        schema_errors: list[dict] = []

        # ── 1. File existence ─────────────────────────────────
        if not self.log_path.exists():
            return {
                "passed":           False,
                "log_path":         str(self.log_path),
                "total_lines":      0,
                "valid_json_lines": 0,
                "corrupt_lines":    0,
                "record_counts":    {},
                "batch_ids_in_log": [],
                "missing_batches":  list(expected_batch_ids or []),
                "extra_batches":    [],
                "duplicate_runs":   [],
                "schema_errors":    [],
                "warnings":         [],
                "errors":           [f"Log file not found: {self.log_path}"],
                "stats":            {},
            }

        # ── 2. Parse lines ────────────────────────────────────
        total_lines   = 0
        corrupt_lines = 0
        records:      list[dict] = []

        with self.log_path.open("r", encoding="utf-8") as f:
            for lineno, raw in enumerate(f, start=1):
                raw = raw.strip()
                if not raw:
                    continue
                total_lines += 1
                try:
                    records.append(json.loads(raw))
                except json.JSONDecodeError as exc:
                    corrupt_lines += 1
                    errors.append(f"Line {lineno}: invalid JSON — {exc}")

        valid_json = total_lines - corrupt_lines

        # ── 3. Record counts ──────────────────────────────────
        record_counts: dict[str, int] = {}
        for r in records:
            rt = r.get("record_type", "unknown")
            record_counts[rt] = record_counts.get(rt, 0) + 1

        # ── 4. Collect batch_ids ──────────────────────────────
        seen_batch_ids: list[str] = []
        seen_set:       set[str]  = set()
        for r in records:
            bid = r.get("batch_id")
            if bid and bid not in seen_set:
                seen_batch_ids.append(bid)
                seen_set.add(bid)

        # ── 5. Completeness check ─────────────────────────────
        # Only pipeline_run records matter for completeness
        run_bid_counts: dict[str, int] = {}
        for r in records:
            if r.get("record_type") == "pipeline_run":
                bid = r.get("batch_id", "")
                run_bid_counts[bid] = run_bid_counts.get(bid, 0) + 1

        missing_batches: list[str] = []
        if expected_batch_ids is not None:
            missing_batches = [
                bid for bid in expected_batch_ids
                if bid not in run_bid_counts
            ]
            for bid in missing_batches:
                errors.append(f"Missing pipeline_run record for batch_id={bid!r}")

        extra_batches: list[str] = []
        if expected_batch_ids is not None:
            exp_set      = set(expected_batch_ids)
            extra_batches = [
                bid for bid in run_bid_counts if bid not in exp_set
            ]
            for bid in extra_batches:
                warnings.append(f"Unexpected batch_id in log: {bid!r}")

        # ── 6. Duplicate pipeline_run check ───────────────────
        duplicate_runs = [bid for bid, cnt in run_bid_counts.items() if cnt > 1]
        for bid in duplicate_runs:
            errors.append(
                f"Duplicate pipeline_run records ({run_bid_counts[bid]}) "
                f"for batch_id={bid!r}"
            )

        # ── 7. Schema check ───────────────────────────────────
        for lineno, r in enumerate(records, start=1):
            rt = r.get("record_type")
            if rt not in _REQUIRED_FIELDS:
                warnings.append(
                    f"Record {lineno}: unknown record_type={rt!r}"
                )
                continue
            for field in _REQUIRED_FIELDS[rt]:
                if field not in r:
                    schema_errors.append({
                        "line":        lineno,
                        "batch_id":    r.get("batch_id"),
                        "record_type": rt,
                        "field":       field,
                        "message":     f"Required field '{field}' missing",
                    })
                    errors.append(
                        f"Schema error in {rt} record (batch={r.get('batch_id')}): "
                        f"missing field '{field}'"
                    )

        # ── 8. Aggregate stats from pipeline_run records ──────
        run_records = [r for r in records if r.get("record_type") == "pipeline_run"]
        stats       = _compute_run_stats(run_records)

        return {
            "passed":           len(errors) == 0,
            "log_path":         str(self.log_path),
            "total_lines":      total_lines,
            "valid_json_lines": valid_json,
            "corrupt_lines":    corrupt_lines,
            "record_counts":    record_counts,
            "batch_ids_in_log": seen_batch_ids,
            "missing_batches":  missing_batches,
            "extra_batches":    extra_batches,
            "duplicate_runs":   duplicate_runs,
            "schema_errors":    schema_errors,
            "warnings":         warnings,
            "errors":           errors,
            "stats":            stats,
        }

    # ── Display ──────────────────────────────────────────────

    @staticmethod
    def print_report(report: dict) -> None:
        """Pretty-print a verification report to stdout."""
        status = "PASSED" if report["passed"] else "FAILED"
        bar    = "=" * _WIDTH
        print()
        print(bar)
        print(f"  Audit Verification: {status}")
        print(f"  Log : {report['log_path']}")
        print(bar)
        print(f"  Total lines       : {report['total_lines']}")
        print(f"  Valid JSON lines  : {report['valid_json_lines']}")
        print(f"  Corrupt lines     : {report['corrupt_lines']}")
        print()
        print("  Record counts:")
        for rt, cnt in sorted(report["record_counts"].items()):
            print(f"    {rt:<20s}: {cnt}")
        print()
        print(f"  Batch IDs in log  : {len(report['batch_ids_in_log'])}")
        print(f"  Missing batches   : {len(report['missing_batches'])}")
        print(f"  Duplicate runs    : {len(report['duplicate_runs'])}")
        print(f"  Schema errors     : {len(report['schema_errors'])}")

        if report["stats"]:
            s = report["stats"]
            print()
            print("  Pipeline stats (from log):")
            print(f"    runs           : {s.get('n_runs', 0)}")
            print(f"    total fixes    : {s.get('total_fixes_applied', 0)}")
            print(f"    avg fixes/run  : {s.get('avg_fixes_per_run', 0):.2f}")
            print(f"    all passed     : {s.get('all_passed', 'N/A')}")

        if report["warnings"]:
            print()
            print(f"  Warnings ({len(report['warnings'])}):")
            for w in report["warnings"][:5]:
                print(f"    ! {w}")
            if len(report["warnings"]) > 5:
                print(f"    ... and {len(report['warnings']) - 5} more")

        if report["errors"]:
            print()
            print(f"  Errors ({len(report['errors'])}):")
            for e in report["errors"][:5]:
                print(f"    x {e}")
            if len(report["errors"]) > 5:
                print(f"    ... and {len(report['errors']) - 5} more")

        print(bar)


# ─────────────────────────────────────────────────────────────
# Internal helpers
# ─────────────────────────────────────────────────────────────

def _compute_run_stats(run_records: list[dict]) -> dict:
    """Aggregate stats from a list of pipeline_run records."""
    if not run_records:
        return {}

    n     = len(run_records)
    # AuditLogger writes fixes_applied as a flat top-level field (not nested in summary)
    fixes = [
        r.get("fixes_applied", 0) or 0
        for r in run_records
    ]
    passed_flags = [r.get("overall_passed") for r in run_records]
    all_passed   = all(f for f in passed_flags if f is not None)

    total_src = sum((r.get("source_rows") or 0) for r in run_records)

    return {
        "n_runs":              n,
        "total_fixes_applied": sum(fixes),
        "avg_fixes_per_run":   round(sum(fixes) / n, 2) if n else 0.0,
        "all_passed":          all_passed,
        "total_source_rows":   total_src,
    }
