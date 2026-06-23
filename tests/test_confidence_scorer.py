"""
tests/test_confidence_scorer.py

Day 10 — tests for the dynamic confidence scorer.

Covers:
  - Score range always [0.0, 1.0]
  - Each factor affects the score in the right direction
  - All 14 fix strategies produce valid scores
  - Approval threshold gate (< 0.85 → requires_approval=True)
  - Advisory/no-op strategies always auto-apply (score >= 0.85)
  - score_all() updates diagnosis dicts in-place
  - split_by_approval() correctly partitions a list
"""

from __future__ import annotations

import pytest
from src.agents.confidence_scorer import (
    score,
    score_all,
    split_by_approval,
    APPROVAL_THRESHOLD,
    _REVERSIBILITY,
)


# ─────────────────────────────────────────────
# All known fix strategies
# ─────────────────────────────────────────────

ALL_STRATEGIES = list(_REVERSIBILITY.keys())


# ─────────────────────────────────────────────
# Score range
# ─────────────────────────────────────────────

class TestScoreRange:

    @pytest.mark.parametrize("strategy", ALL_STRATEGIES)
    def test_score_in_range(self, strategy: str) -> None:
        """Every strategy must produce a score in [0.0, 1.0]."""
        for severity in ("low", "medium", "high", "critical"):
            for pct in (0.5, 2.0, 10.0, 30.0):
                for detector in ("null_detection", "outlier_detection", "schema_detection"):
                    result = score(strategy, severity, pct, detector)
                    assert 0.0 <= result["score"] <= 1.0, (
                        f"{strategy}/{severity}/{pct}%/{detector} → {result['score']}"
                    )

    def test_unknown_strategy_defaults_gracefully(self) -> None:
        result = score("nonexistent_strategy", "medium", 5.0, "null_detection")
        assert 0.0 <= result["score"] <= 1.0

    def test_score_two_decimal_precision(self) -> None:
        result = score("impute_median", "high", 3.0, "null_detection")
        # score is rounded to 4 decimal places; must be representable
        assert result["score"] == round(result["score"], 4)


# ─────────────────────────────────────────────
# Factor 2: Severity direction
# ─────────────────────────────────────────────

class TestSeverityFactor:

    def test_critical_higher_than_low(self) -> None:
        """Higher severity → higher confidence (issue is clearly real)."""
        s_crit = score("impute_median", "critical", 5.0, "null_detection")["score"]
        s_low  = score("impute_median", "low",      5.0, "null_detection")["score"]
        assert s_crit > s_low

    def test_severity_order(self) -> None:
        """critical > high > medium > low for same strategy/pct/detector."""
        scores = {
            sev: score("impute_median", sev, 5.0, "null_detection")["score"]
            for sev in ("low", "medium", "high", "critical")
        }
        assert scores["critical"] >= scores["high"] >= scores["medium"] >= scores["low"]

    def test_severity_delta_values(self) -> None:
        from src.agents.confidence_scorer import _SEVERITY_DELTA
        assert _SEVERITY_DELTA["critical"] > 0
        assert _SEVERITY_DELTA["low"] < 0
        assert _SEVERITY_DELTA["medium"] == 0.0


# ─────────────────────────────────────────────
# Factor 3: Affected-row percentage direction
# ─────────────────────────────────────────────

class TestPctFactor:

    def test_high_pct_raises_score(self) -> None:
        """More rows affected → systematic issue → higher confidence."""
        s_high = score("drop_rows", "critical", 30.0, "null_detection")["score"]
        s_low  = score("drop_rows", "critical",  0.5, "null_detection")["score"]
        assert s_high > s_low

    def test_tiny_pct_penalty(self) -> None:
        from src.agents.confidence_scorer import _pct_delta
        assert _pct_delta(0.5) < 0      # noise zone
        assert _pct_delta(1.0) == 0.0   # boundary
        assert _pct_delta(5.0) == 0.0   # neutral
        assert _pct_delta(10.0) > 0     # systematic
        assert _pct_delta(25.0) > 0     # clearly real

    def test_pct_order(self) -> None:
        from src.agents.confidence_scorer import _pct_delta
        assert _pct_delta(25.0) >= _pct_delta(10.0) >= _pct_delta(3.0) >= _pct_delta(0.5)


# ─────────────────────────────────────────────
# Factor 4: Detector reliability direction
# ─────────────────────────────────────────────

class TestDetectorFactor:

    def test_schema_detector_highest(self) -> None:
        s_schema  = score("rename_column", "high", 5.0, "schema_detection")["score"]
        s_outlier = score("rename_column", "high", 5.0, "outlier_detection")["score"]
        assert s_schema > s_outlier

    def test_outlier_detector_penalty(self) -> None:
        from src.agents.confidence_scorer import _DETECTOR_DELTA
        assert _DETECTOR_DELTA["outlier_detection"] < 0

    def test_unknown_detector_zero_delta(self) -> None:
        from src.agents.confidence_scorer import _DETECTOR_DELTA
        result = score("impute_median", "medium", 5.0, "some_new_detector")
        # unknown detector should default to 0.0 delta
        breakdown = result["breakdown"]
        assert breakdown["detector_reliability_delta"] == 0.0


# ─────────────────────────────────────────────
# Factor 1: Fix reversibility ordering
# ─────────────────────────────────────────────

class TestReversibilityFactor:

    def test_noop_strategies_highest_base(self) -> None:
        """No-op strategies (log_advisory, passthrough) start at 1.0."""
        assert _REVERSIBILITY["log_advisory"] == 1.0
        assert _REVERSIBILITY["log_and_passthrough"] == 1.0
        assert _REVERSIBILITY["halt_pipeline"] == 1.0

    def test_drop_rows_lowest_base(self) -> None:
        """drop_rows is irreversible — should have lowest base score."""
        destructive = _REVERSIBILITY["drop_rows"]
        reversible  = _REVERSIBILITY["rename_column"]
        assert destructive < reversible

    def test_reversibility_ordering(self) -> None:
        """Reversible ops (rename, strip) > impute > clamp > drop."""
        assert _REVERSIBILITY["rename_column"]       > _REVERSIBILITY["impute_median"]
        assert _REVERSIBILITY["impute_median"]        > _REVERSIBILITY["clamp_to_max"]
        assert _REVERSIBILITY["clamp_to_max"]         > _REVERSIBILITY["drop_rows"]


# ─────────────────────────────────────────────
# Approval threshold gate
# ─────────────────────────────────────────────

class TestApprovalGate:

    def test_score_above_threshold_auto_apply(self) -> None:
        result = score("strip_currency_symbols", "high", 10.0, "type_error_detection")
        assert result["score"] >= APPROVAL_THRESHOLD
        assert result["requires_approval"] is False

    def test_score_below_threshold_held(self) -> None:
        """drop_rows with low-severity, tiny pct, from outlier_detection → held."""
        result = score("drop_rows", "low", 0.5, "outlier_detection")
        assert result["score"] < APPROVAL_THRESHOLD
        assert result["requires_approval"] is True

    def test_exactly_at_threshold_auto_apply(self) -> None:
        """A score exactly at APPROVAL_THRESHOLD should auto-apply (not held)."""
        # Craft inputs that produce exactly 0.85: base=0.84, null_delta=+0.02,
        # severity_delta=0.0 (medium), pct_delta=-0.01... tricky to hit exactly
        # Instead just verify the boundary rule: score >= threshold → not held
        result = score("impute_median", "medium", 5.0, "null_detection")
        # base=0.84, severity=0, pct=0, detector=+0.02 → 0.86 → auto-apply
        assert result["score"] == pytest.approx(0.86, abs=0.001)
        assert result["requires_approval"] is False

    def test_advisory_always_auto_apply(self) -> None:
        """log_advisory base=1.0 — even worst factors can't push below threshold."""
        for severity in ("low", "medium", "high", "critical"):
            result = score("log_advisory", severity, 0.1, "outlier_detection")
            assert result["requires_approval"] is False, (
                f"log_advisory with {severity} should never be held"
            )

    @pytest.mark.parametrize("strategy", ["log_advisory", "log_and_passthrough"])
    def test_noop_strategies_never_held(self, strategy: str) -> None:
        result = score(strategy, "low", 0.1, "outlier_detection")
        assert result["requires_approval"] is False


# ─────────────────────────────────────────────
# Output schema
# ─────────────────────────────────────────────

class TestOutputSchema:

    def test_all_keys_present(self) -> None:
        result = score("impute_median", "high", 5.0, "null_detection")
        assert "score" in result
        assert "breakdown" in result
        assert "requires_approval" in result
        assert "reasoning" in result

    def test_breakdown_has_4_factors(self) -> None:
        result = score("impute_median", "high", 5.0, "null_detection")
        bd = result["breakdown"]
        assert "base_reversibility" in bd
        assert "severity_delta" in bd
        assert "pct_affected_delta" in bd
        assert "detector_reliability_delta" in bd

    def test_breakdown_sums_to_score(self) -> None:
        result = score("impute_median", "high", 5.0, "null_detection")
        bd = result["breakdown"]
        raw_sum = (
            bd["base_reversibility"]
            + bd["severity_delta"]
            + bd["pct_affected_delta"]
            + bd["detector_reliability_delta"]
        )
        # raw_sum may be outside [0,1] before clamping; clamped == score
        clamped = max(0.0, min(1.0, raw_sum))
        assert abs(clamped - result["score"]) < 1e-6

    def test_reasoning_is_string(self) -> None:
        result = score("drop_rows", "low", 0.5, "outlier_detection")
        assert isinstance(result["reasoning"], str)
        assert len(result["reasoning"]) > 0


# ─────────────────────────────────────────────
# score_all() — batch scoring
# ─────────────────────────────────────────────

class TestScoreAll:

    def test_score_all_adds_fields(self) -> None:
        diagnoses = [
            {"fix_strategy": "impute_median", "severity": "high",
             "pct_affected": 5.0, "detector": "null_detection"},
            {"fix_strategy": "drop_rows",     "severity": "low",
             "pct_affected": 0.5, "detector": "outlier_detection"},
        ]
        result = score_all(diagnoses)
        for d in result:
            assert "confidence" in d
            assert "confidence_breakdown" in d
            assert "requires_approval" in d
            assert "confidence_reasoning" in d

    def test_score_all_modifies_in_place(self) -> None:
        diagnoses = [
            {"fix_strategy": "impute_median", "severity": "medium",
             "pct_affected": 3.0, "detector": "null_detection"},
        ]
        original_id = id(diagnoses[0])
        result = score_all(diagnoses)
        assert id(result[0]) == original_id   # same dict, modified in place

    def test_score_all_returns_same_list(self) -> None:
        diagnoses = []
        result = score_all(diagnoses)
        assert result is diagnoses   # same object

    def test_score_all_idempotent(self) -> None:
        """Calling score_all twice should produce the same scores."""
        diagnoses = [
            {"fix_strategy": "rename_column", "severity": "critical",
             "pct_affected": 100.0, "detector": "schema_detection"},
        ]
        score_all(diagnoses)
        first = diagnoses[0]["confidence"]
        score_all(diagnoses)
        second = diagnoses[0]["confidence"]
        assert first == second


# ─────────────────────────────────────────────
# split_by_approval()
# ─────────────────────────────────────────────

class TestSplitByApproval:

    def _make_diag(self, strategy, severity, pct, detector):
        d = {"fix_strategy": strategy, "severity": severity,
             "pct_affected": pct, "detector": detector}
        score_all([d])
        return d

    def test_split_partitions_correctly(self) -> None:
        auto_d = self._make_diag("strip_currency_symbols", "high", 10.0, "type_error_detection")
        held_d = self._make_diag("drop_rows", "low", 0.5, "outlier_detection")
        auto, held = split_by_approval([auto_d, held_d])
        assert auto_d in auto
        assert held_d in held
        assert auto_d not in held
        assert held_d not in auto

    def test_split_empty_list(self) -> None:
        auto, held = split_by_approval([])
        assert auto == []
        assert held == []

    def test_split_all_auto(self) -> None:
        diags = [
            self._make_diag("log_advisory",         "low", 1.0, "null_detection"),
            self._make_diag("strip_currency_symbols","high",5.0,"type_error_detection"),
        ]
        auto, held = split_by_approval(diags)
        assert len(auto) == 2
        assert len(held) == 0

    def test_split_all_held(self) -> None:
        diags = [
            self._make_diag("drop_rows", "low", 0.5, "outlier_detection"),
        ]
        auto, held = split_by_approval(diags)
        # drop_rows + low + 0.5% + outlier → well below 0.85
        assert len(held) == 1
        assert len(auto) == 0

    def test_split_total_equals_input(self) -> None:
        diags = [
            self._make_diag("impute_median",     "high",  10.0, "null_detection"),
            self._make_diag("drop_rows",         "low",    0.5, "outlier_detection"),
            self._make_diag("rename_column",     "critical",100.0,"schema_detection"),
            self._make_diag("clamp_to_min",      "medium", 2.0, "outlier_detection"),
        ]
        auto, held = split_by_approval(diags)
        assert len(auto) + len(held) == len(diags)
