"""
tests/test_evaluator.py

Day 12 — tests for the evaluation framework.

Covers:
  - match_injections_to_detections(): TP, FN, FP identification
  - precision_recall_f1(): formula correctness, edge cases
  - healing_score(): null fill, type coerce, outlier clamp, schema rename
  - evaluate(): end-to-end integration
  - Edge cases: empty manifest, empty diagnoses, perfect score, zero score
"""

from __future__ import annotations

import pandas as pd
import numpy as np
import pytest

from src.evaluation.evaluator import (
    match_injections_to_detections,
    precision_recall_f1,
    healing_score,
    evaluate,
    _injection_units,
)


# ─────────────────────────────────────────────
# Fixtures / helpers
# ─────────────────────────────────────────────

def _manifest(injections: list[dict], source_rows: int = 1000) -> dict:
    return {
        "batch_id":        "test_batch",
        "source_rows":     source_rows,
        "injection_types": [i["injection_type"] for i in injections],
        "injections":      injections,
    }


def _null_inj(col: str, rows: int = 100) -> dict:
    return {
        "injection_type": "nulls",
        "details": [{"column": col, "null_rate": 0.10, "rows_injected": rows}],
        "total_rows_affected": rows,
    }


def _type_inj(col: str, rows: int = 200) -> dict:
    return {
        "injection_type": "type_errors",
        "details": [{"column": col, "error_type": "units_suffix",
                     "rate": 0.20, "rows_injected": rows}],
        "total_rows_affected": rows,
    }


def _outlier_inj(col: str, value: float = -50.0, rows: int = 50) -> dict:
    return {
        "injection_type": "outliers",
        "details": [{"column": col, "injected_value": value,
                     "rate": 0.05, "rows_injected": rows}],
        "total_rows_affected": rows,
    }


def _schema_inj(old_col: str, new_col: str, source_rows: int = 1000) -> dict:
    return {
        "injection_type": "schema_drift",
        "details": {"renamed": {old_col: new_col}, "dropped": [], "added": {}},
        "total_rows_affected": source_rows,
    }


def _diag(detector: str, col: str, issue_type: str = "null_rate_exceeded",
          fix_params: dict | None = None) -> dict:
    return {
        "detector":   detector,
        "column":     col,
        "issue_type": issue_type,
        "fix_params": fix_params or {},
        "confidence": 0.90,
        "requires_approval": False,
    }


def _rename_diag(to_col: str, from_col: str) -> dict:
    return {
        "detector":   "schema_detection",
        "column":     from_col,
        "issue_type": "probable_rename",
        "fix_params": {"from_col": from_col, "to_col": to_col},
        "confidence": 0.92,
        "requires_approval": False,
    }


# ─────────────────────────────────────────────
# _injection_units()
# ─────────────────────────────────────────────

class TestInjectionUnits:

    def test_null_produces_one_unit_per_column(self):
        m = _manifest([_null_inj("fare_amount"), _null_inj("trip_distance")])
        # Replace with multi-column null inj
        m["injections"] = [{
            "injection_type": "nulls",
            "details": [
                {"column": "fare_amount",    "null_rate": 0.08, "rows_injected": 400},
                {"column": "trip_distance",  "null_rate": 0.03, "rows_injected": 150},
            ],
            "total_rows_affected": 550,
        }]
        units = _injection_units(m)
        assert len(units) == 2
        cols = {u["column"] for u in units}
        assert cols == {"fare_amount", "trip_distance"}

    def test_schema_rename_produces_unit_with_original_col(self):
        m = _manifest([_schema_inj("PULocationID", "pickup_location_id")])
        units = _injection_units(m)
        assert len(units) == 1
        assert units[0]["column"] == "PULocationID"
        assert units[0]["detector"] == "schema_detection"

    def test_detector_mapped_correctly(self):
        m = _manifest([_null_inj("col1"), _type_inj("col2"),
                       _outlier_inj("col3"), _schema_inj("col4", "col4_new")])
        units = _injection_units(m)
        by_type = {u["injection_type"]: u["detector"] for u in units}
        assert by_type["nulls"]        == "null_detection"
        assert by_type["type_errors"]  == "type_error_detection"
        assert by_type["outliers"]     == "outlier_detection"
        assert by_type["schema_drift"] == "schema_detection"

    def test_empty_manifest_no_units(self):
        assert _injection_units(_manifest([])) == []


# ─────────────────────────────────────────────
# match_injections_to_detections()
# ─────────────────────────────────────────────

class TestMatchInjections:

    def test_tp_null_detection(self):
        manifest  = _manifest([_null_inj("fare_amount")])
        diagnoses = [_diag("null_detection", "fare_amount", "null_rate_exceeded")]
        matches   = match_injections_to_detections(manifest, diagnoses)
        tps = [m for m in matches if m["detected"] and not m.get("is_fp")]
        assert len(tps) == 1
        assert tps[0]["column"] == "fare_amount"

    def test_fn_undetected_injection(self):
        manifest  = _manifest([_null_inj("fare_amount")])
        diagnoses = []   # nothing detected
        matches   = match_injections_to_detections(manifest, diagnoses)
        fns = [m for m in matches if not m["detected"]]
        assert len(fns) == 1

    def test_fp_detection_on_non_injected_column(self):
        manifest  = _manifest([_null_inj("fare_amount")])
        diagnoses = [
            _diag("null_detection", "fare_amount",    "null_rate_exceeded"),  # TP
            _diag("null_detection", "trip_distance",  "null_rate_exceeded"),  # FP
        ]
        matches = match_injections_to_detections(manifest, diagnoses)
        fps = [m for m in matches if m.get("is_fp")]
        assert len(fps) == 1
        assert fps[0]["column"] == "trip_distance"

    def test_schema_rename_detected_via_fix_params(self):
        manifest  = _manifest([_schema_inj("PULocationID", "pickup_location_id")])
        diagnoses = [_rename_diag(to_col="PULocationID", from_col="pickup_location_id")]
        matches   = match_injections_to_detections(manifest, diagnoses)
        tps = [m for m in matches if m["detected"] and not m.get("is_fp")]
        assert len(tps) == 1

    def test_schema_rename_fn_when_wrong_column_detected(self):
        manifest  = _manifest([_schema_inj("PULocationID", "pickup_location_id")])
        # Rename detected for a different column — doesn't match injection
        diagnoses = [_rename_diag(to_col="DOLocationID", from_col="do_location_id")]
        matches   = match_injections_to_detections(manifest, diagnoses)
        fns = [m for m in matches if not m["detected"] and not m.get("is_fp")]
        assert len(fns) == 1

    def test_multiple_injections_all_detected(self):
        manifest = _manifest([
            _null_inj("fare_amount"),
            _type_inj("trip_distance"),
        ])
        diagnoses = [
            _diag("null_detection",       "fare_amount",   "null_rate_exceeded"),
            _diag("type_error_detection", "trip_distance", "unparseable_values"),
        ]
        matches = match_injections_to_detections(manifest, diagnoses)
        tps = [m for m in matches if m["detected"] and not m.get("is_fp")]
        assert len(tps) == 2

    def test_empty_manifest_no_matches(self):
        matches = match_injections_to_detections(_manifest([]), [])
        assert matches == []

    def test_detections_without_any_injection_are_not_fp(self):
        # FP only counted for detectors that correspond to an injection type
        manifest  = _manifest([_null_inj("fare_amount")])  # only nulls injected
        diagnoses = [
            _diag("null_detection",    "fare_amount",   "null_rate_exceeded"),  # TP
            _diag("schema_detection",  "some_col",      "missing_column"),      # NOT FP (schema not in injection types)
        ]
        matches = match_injections_to_detections(manifest, diagnoses)
        fps = [m for m in matches if m.get("is_fp")]
        assert len(fps) == 0  # schema not an injected detector here


# ─────────────────────────────────────────────
# precision_recall_f1()
# ─────────────────────────────────────────────

class TestPrecisionRecallF1:

    def _run(self, tp: int, fp: int, fn: int) -> dict:
        matches = (
            [{"detected": True,  "is_fp": False, "detector": "null_detection"}] * tp +
            [{"detected": True,  "is_fp": True,  "detector": "null_detection"}] * fp +
            [{"detected": False, "detector": "null_detection"}]                 * fn
        )
        return precision_recall_f1(matches)["overall"]

    def test_perfect_score(self):
        m = self._run(tp=3, fp=0, fn=0)
        assert m["precision"] == pytest.approx(1.0)
        assert m["recall"]    == pytest.approx(1.0)
        assert m["f1"]        == pytest.approx(1.0)

    def test_zero_score_all_fn(self):
        m = self._run(tp=0, fp=0, fn=3)
        assert m["recall"]    == pytest.approx(0.0)
        assert m["precision"] == pytest.approx(0.0)
        assert m["f1"]        == pytest.approx(0.0)

    def test_zero_precision_all_fp(self):
        m = self._run(tp=0, fp=5, fn=0)
        assert m["precision"] == pytest.approx(0.0)
        assert m["f1"]        == pytest.approx(0.0)

    def test_formula_precision(self):
        m = self._run(tp=2, fp=2, fn=0)
        assert m["precision"] == pytest.approx(0.5)
        assert m["recall"]    == pytest.approx(1.0)

    def test_formula_recall(self):
        m = self._run(tp=2, fp=0, fn=2)
        assert m["precision"] == pytest.approx(1.0)
        assert m["recall"]    == pytest.approx(0.5)

    def test_f1_is_harmonic_mean(self):
        m = self._run(tp=1, fp=1, fn=1)
        p = 1 / (1 + 1)   # 0.5
        r = 1 / (1 + 1)   # 0.5
        expected_f1 = 2 * p * r / (p + r)
        assert m["f1"] == pytest.approx(expected_f1, abs=0.001)

    def test_counts_correct(self):
        m = self._run(tp=3, fp=2, fn=1)
        assert m["tp"] == 3
        assert m["fp"] == 2
        assert m["fn"] == 1

    def test_empty_matches(self):
        result = precision_recall_f1([])["overall"]
        assert result["tp"] == 0
        assert result["f1"] == pytest.approx(0.0)

    def test_by_detector_present(self):
        matches = [
            {"detected": True,  "is_fp": False, "detector": "null_detection"},
            {"detected": True,  "is_fp": True,  "detector": "outlier_detection"},
        ]
        result = precision_recall_f1(matches)
        assert "null_detection"    in result["by_detector"]
        assert "outlier_detection" in result["by_detector"]
        assert result["by_detector"]["null_detection"]["tp"] == 1
        assert result["by_detector"]["outlier_detection"]["fp"] == 1


# ─────────────────────────────────────────────
# healing_score()
# ─────────────────────────────────────────────

class TestHealingScore:

    def test_null_healing_full(self):
        """All null rows fixed → healing rate 1.0."""
        n = 100
        before = pd.DataFrame({"fare_amount": [None] * n + [10.0] * (1000 - n)})
        after  = pd.DataFrame({"fare_amount": [5.0]  * 1000})  # all filled
        manifest = _manifest([{
            "injection_type": "nulls",
            "details": [{"column": "fare_amount", "null_rate": 0.1, "rows_injected": n}],
            "total_rows_affected": n,
        }])
        h = healing_score(manifest, before, after)
        null_res = h["by_injection"][0]
        assert null_res["healing_rate"] == pytest.approx(1.0)

    def test_null_healing_partial(self):
        """Half the nulls fixed → healing rate 0.5."""
        before = pd.DataFrame({"col": [None] * 100 + [1.0] * 900})
        after  = pd.DataFrame({"col": [1.0] * 50 + [None] * 50 + [1.0] * 900})
        manifest = _manifest([{
            "injection_type": "nulls",
            "details": [{"column": "col", "null_rate": 0.1, "rows_injected": 100}],
            "total_rows_affected": 100,
        }])
        h = healing_score(manifest, before, after)
        assert h["by_injection"][0]["healing_rate"] == pytest.approx(0.5)

    def test_null_healing_zero(self):
        """No nulls fixed → healing rate 0.0."""
        before = pd.DataFrame({"col": [None] * 100 + [1.0] * 900})
        after  = pd.DataFrame({"col": before["col"]})  # unchanged
        manifest = _manifest([{
            "injection_type": "nulls",
            "details": [{"column": "col", "null_rate": 0.1, "rows_injected": 100}],
            "total_rows_affected": 100,
        }])
        h = healing_score(manifest, before, after)
        assert h["by_injection"][0]["healing_rate"] == pytest.approx(0.0)

    def test_outlier_healing_full(self):
        """All bad outlier values replaced → healing rate 1.0."""
        BAD = -50.0
        before = pd.DataFrame({"fare": [BAD] * 50 + [10.0] * 950})
        after  = pd.DataFrame({"fare": [10.0] * 1000})  # all clamped
        manifest = _manifest([{
            "injection_type": "outliers",
            "details": [{"column": "fare", "injected_value": BAD,
                         "rate": 0.05, "rows_injected": 50}],
            "total_rows_affected": 50,
        }])
        h = healing_score(manifest, before, after)
        assert h["by_injection"][0]["healing_rate"] == pytest.approx(1.0)

    def test_outlier_healing_zero(self):
        """Outlier values untouched → healing rate 0.0."""
        BAD = -50.0
        df = pd.DataFrame({"fare": [BAD] * 50 + [10.0] * 950})
        manifest = _manifest([{
            "injection_type": "outliers",
            "details": [{"column": "fare", "injected_value": BAD,
                         "rate": 0.05, "rows_injected": 50}],
            "total_rows_affected": 50,
        }])
        h = healing_score(manifest, df, df.copy())
        assert h["by_injection"][0]["healing_rate"] == pytest.approx(0.0)

    def test_schema_rename_healing_detected(self):
        """Column renamed back → healing rate 1.0."""
        before   = pd.DataFrame({"pickup_location_id": [1] * 1000})
        after    = pd.DataFrame({"PULocationID": [1] * 1000})  # renamed back
        manifest = _manifest([_schema_inj("PULocationID", "pickup_location_id")],
                             source_rows=1000)
        h = healing_score(manifest, before, after)
        sch = h["by_injection"][0]
        assert sch["healing_rate"] == pytest.approx(1.0)

    def test_schema_rename_not_healed(self):
        """Column still has wrong name → healing rate 0.0."""
        before   = pd.DataFrame({"pickup_location_id": [1] * 1000})
        manifest = _manifest([_schema_inj("PULocationID", "pickup_location_id")],
                             source_rows=1000)
        h = healing_score(manifest, before, before.copy())
        sch = h["by_injection"][0]
        assert sch["healing_rate"] == pytest.approx(0.0)

    def test_overall_rate_is_weighted_average(self):
        """Overall healing rate = total_fixed / total_injected."""
        before = pd.DataFrame({
            "a": [None] * 100 + [1.0] * 900,
            "b": [None] * 200 + [2.0] * 800,
        })
        after = pd.DataFrame({
            "a": [1.0] * 1000,   # all 100 nulls fixed
            "b": [None] * 200 + [2.0] * 800,   # nothing fixed
        })
        manifest = _manifest([{
            "injection_type": "nulls",
            "details": [
                {"column": "a", "null_rate": 0.1, "rows_injected": 100},
                {"column": "b", "null_rate": 0.2, "rows_injected": 200},
            ],
            "total_rows_affected": 300,
        }])
        h = healing_score(manifest, before, after)
        # 100 fixed / 300 injected = 0.333...
        assert h["overall_healing_rate"] == pytest.approx(100 / 300, abs=0.001)

    def test_empty_manifest_healing_zero(self):
        df = pd.DataFrame({"a": [1.0] * 100})
        h = healing_score(_manifest([]), df, df.copy())
        assert h["overall_healing_rate"] == pytest.approx(0.0)
        assert h["by_injection"] == []

    def test_missing_column_in_after_df(self):
        """Column dropped during healing — should not crash, rate=0."""
        before = pd.DataFrame({"col": [None] * 100 + [1.0] * 900})
        after  = pd.DataFrame({"other_col": [1.0] * 1000})  # col missing
        manifest = _manifest([{
            "injection_type": "nulls",
            "details": [{"column": "col", "null_rate": 0.1, "rows_injected": 100}],
            "total_rows_affected": 100,
        }])
        h = healing_score(manifest, before, after)
        assert h["by_injection"][0]["healing_rate"] == pytest.approx(0.0)


# ─────────────────────────────────────────────
# evaluate() — integration
# ─────────────────────────────────────────────

class TestEvaluate:

    def test_output_keys_present(self):
        manifest = _manifest([_null_inj("col")])
        diag_report = {"diagnoses": []}
        df = pd.DataFrame({"col": [1.0] * 100})
        result = evaluate(manifest, diag_report, df, df.copy())
        for key in ("batch_id", "source_rows", "injection_types",
                    "detection", "matches", "healing"):
            assert key in result, f"Missing key: {key}"

    def test_perfect_detection_and_healing(self):
        """Inject null on col, detect it, fix it → F1=1.0, healing=1.0."""
        N_NULL = 100
        manifest = _manifest([{
            "injection_type": "nulls",
            "details": [{"column": "col", "null_rate": 0.1, "rows_injected": N_NULL}],
            "total_rows_affected": N_NULL,
        }])
        diag_report = {"diagnoses": [
            _diag("null_detection", "col", "null_rate_exceeded")
        ]}
        before = pd.DataFrame({"col": [None] * N_NULL + [1.0] * 900})
        after  = pd.DataFrame({"col": [1.0] * 1000})

        result = evaluate(manifest, diag_report, before, after)
        assert result["detection"]["overall"]["f1"]        == pytest.approx(1.0)
        assert result["healing"]["overall_healing_rate"]   == pytest.approx(1.0)

    def test_zero_detection_zero_healing(self):
        """Inject null, detect nothing, fix nothing."""
        manifest = _manifest([{
            "injection_type": "nulls",
            "details": [{"column": "col", "null_rate": 0.1, "rows_injected": 100}],
            "total_rows_affected": 100,
        }])
        df = pd.DataFrame({"col": [None] * 100 + [1.0] * 900})
        result = evaluate(manifest, {"diagnoses": []}, df, df.copy())
        assert result["detection"]["overall"]["recall"]       == pytest.approx(0.0)
        assert result["healing"]["overall_healing_rate"]      == pytest.approx(0.0)

    def test_batch_id_passed_through(self):
        manifest = _manifest([])
        manifest["batch_id"] = "my_batch"
        result = evaluate(manifest, {"diagnoses": []},
                          pd.DataFrame(), pd.DataFrame())
        assert result["batch_id"] == "my_batch"
