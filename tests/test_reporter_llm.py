"""
tests/test_reporter_llm.py

Day 22 — LLM Reporter test suite

Tests reporter_llm.generate_report(), is_ollama_available(), _build_prompt(),
the fallback mechanism, reporter_llm_node, and make_reporter_llm_graph().
All Ollama HTTP calls are mocked — no running Ollama required.

Test classes
────────────
TestIsOllamaAvailable    (5)  — health-check: 200 → True, errors → False
TestBuildPrompt          (7)  — prompt content: batch_id, rows, applied, None safety
TestGenerateReportLLM   (10)  — success path: correct HTTP call, response handling
TestFallbackBehavior     (8)  — fallback: connection errors, empty response, HTTP errors
TestReporterLLMNode     (10)  — LangGraph node: interface, error guard, fixer_report=None
TestLLMGraphIntegration  (8)  — make_reporter_llm_graph(): compiles, runs, produces output

Total: 48 tests
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest
import requests

from src.agents.reporter_llm import (
    OLLAMA_HOST,
    OLLAMA_MODEL,
    _build_prompt,
    _fallback,
    generate_report,
    is_ollama_available,
)
from src.agents.reporter_agent import (
    make_reporter_llm_graph,
    reporter_llm_node,
)
from src.agents.graph_state import make_initial_state, PipelineState


# ─────────────────────────────────────────────────────────────
# Shared fixtures
# ─────────────────────────────────────────────────────────────

COLS = ["fare_amount", "trip_distance", "tip_amount", "total_amount", "passenger_count"]


def _make_profile() -> dict:
    return {
        "dataset": "synthetic_test",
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


def _make_clean_df(n: int = 200) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    return pd.DataFrame({
        "fare_amount":     rng.uniform(5.0,  50.0, n),
        "trip_distance":   rng.uniform(0.5,  20.0, n),
        "tip_amount":      rng.uniform(0.0,  20.0, n),
        "total_amount":    rng.uniform(5.0, 100.0, n),
        "passenger_count": rng.integers(1, 7, n).astype(float),
    })


def _make_broken_df(n: int = 200) -> pd.DataFrame:
    df = _make_clean_df(n)
    df.loc[:19,  "fare_amount"]    = np.nan
    df.loc[20:29, "trip_distance"] = 999.0
    return df


def _make_monitor_report(total_rows: int = 200, total_issues: int = 2) -> dict:
    return {
        "batch_id": "test_batch",
        "total_rows": total_rows,
        "overall_passed": total_issues == 0,
        "issue_summary": {
            "total":    total_issues,
            "high":     1 if total_issues >= 1 else 0,
            "medium":   1 if total_issues >= 2 else 0,
            "low":      0,
            "by_detector": {"null_detection": 1, "outlier_detection": 1},
        },
        "all_issues": [],
        "detectors":  {},
    }


def _make_diagnosis_report(total: int = 2, auto: int = 2, approval: int = 0) -> dict:
    return {
        "summary": {
            "total_diagnoses":    total,
            "auto_apply":         auto,
            "requires_approval":  approval,
            "by_strategy":        {"impute_median": 1, "clamp_to_max": 1},
        },
        "action_plan": [],
    }


def _make_fixer_report(applied: int = 2, skipped: int = 0) -> dict:
    return {
        "halted": False,
        "halt_reason": None,
        "summary": {
            "applied":          applied,
            "skipped_approval": skipped,
            "advisory":         0,
            "failed":           0,
            "columns_repaired": ["fare_amount", "trip_distance"] if applied > 0 else [],
        },
        "repairs": [],
        "approval_queue": [],
        "advisories": [],
    }


def _make_ollama_response(text: str) -> MagicMock:
    """Build a mock requests.Response for a successful Ollama call."""
    mock = MagicMock()
    mock.status_code = 200
    mock.json.return_value = {"response": text, "done": True}
    mock.raise_for_status.return_value = None
    return mock


# ─────────────────────────────────────────────────────────────
# TestIsOllamaAvailable
# ─────────────────────────────────────────────────────────────

class TestIsOllamaAvailable:
    """is_ollama_available() hits /api/tags and returns True/False."""

    def test_returns_true_on_200(self):
        mock_resp = MagicMock(status_code=200)
        with patch("requests.get", return_value=mock_resp):
            assert is_ollama_available("http://localhost:11434") is True

    def test_returns_false_on_connection_refused(self):
        with patch("requests.get", side_effect=requests.ConnectionError("refused")):
            assert is_ollama_available() is False

    def test_returns_false_on_timeout(self):
        with patch("requests.get", side_effect=requests.Timeout("timed out")):
            assert is_ollama_available() is False

    def test_custom_host_is_used(self):
        mock_resp = MagicMock(status_code=200)
        with patch("requests.get", return_value=mock_resp) as mock_get:
            is_ollama_available("http://myhost:11434")
            url = mock_get.call_args[0][0]
            assert "myhost" in url

    def test_does_not_raise_on_any_exception(self):
        with patch("requests.get", side_effect=RuntimeError("unexpected")):
            try:
                result = is_ollama_available()
            except Exception as exc:
                pytest.fail(f"is_ollama_available raised: {exc}")
            assert result is False


# ─────────────────────────────────────────────────────────────
# TestBuildPrompt
# ─────────────────────────────────────────────────────────────

class TestBuildPrompt:
    """_build_prompt() assembles the correct text from report dicts."""

    def _prompt(self, **kwargs):
        return _build_prompt(
            _make_monitor_report(),
            _make_diagnosis_report(),
            _make_fixer_report(),
            batch_id=kwargs.get("batch_id", "b001"),
            pass_number=kwargs.get("pass_number", 1),
        )

    def test_returns_string(self):
        assert isinstance(self._prompt(), str)

    def test_contains_batch_id(self):
        p = _build_prompt(None, None, _make_fixer_report(),
                          batch_id="MY_BATCH_42", pass_number=1)
        assert "MY_BATCH_42" in p

    def test_contains_pass_number(self):
        p = _build_prompt(None, None, _make_fixer_report(),
                          batch_id="b", pass_number=3)
        assert "3" in p

    def test_contains_row_count(self):
        mon = _make_monitor_report(total_rows=500)
        p = _build_prompt(mon, None, _make_fixer_report(), batch_id="b", pass_number=1)
        assert "500" in p

    def test_contains_applied_count(self):
        fix = _make_fixer_report(applied=7)
        p = _build_prompt(None, None, fix, batch_id="b", pass_number=1)
        assert "7" in p

    def test_none_monitor_report_no_exception(self):
        try:
            _build_prompt(None, None, _make_fixer_report(),
                          batch_id="b", pass_number=1)
        except Exception as exc:
            pytest.fail(f"_build_prompt raised with None monitor: {exc}")

    def test_none_diagnosis_report_no_exception(self):
        try:
            _build_prompt(_make_monitor_report(), None, _make_fixer_report(),
                          batch_id="b", pass_number=1)
        except Exception as exc:
            pytest.fail(f"_build_prompt raised with None diagnosis: {exc}")


# ─────────────────────────────────────────────────────────────
# TestGenerateReportLLM
# ─────────────────────────────────────────────────────────────

class TestGenerateReportLLM:
    """generate_report() on the success path — Ollama call mocked."""

    LLM_TEXT = "The pipeline processed 200 rows and fixed 2 issues autonomously."

    def _call(self, **kwargs):
        mock_resp = _make_ollama_response(self.LLM_TEXT)
        with patch("requests.post", return_value=mock_resp):
            return generate_report(
                kwargs.get("monitor",   _make_monitor_report()),
                kwargs.get("diagnosis", _make_diagnosis_report()),
                kwargs.get("fixer",     _make_fixer_report()),
                batch_id=kwargs.get("batch_id",    "test"),
                pass_number=kwargs.get("pass_number", 1),
            )

    def test_returns_string(self):
        assert isinstance(self._call(), str)

    def test_returns_llm_response_text(self):
        result = self._call()
        assert result == self.LLM_TEXT

    def test_calls_post_with_generate_endpoint(self):
        mock_resp = _make_ollama_response(self.LLM_TEXT)
        with patch("requests.post", return_value=mock_resp) as mock_post:
            generate_report(None, None, _make_fixer_report(), batch_id="b", pass_number=1)
            url = mock_post.call_args[0][0]
            assert "/api/generate" in url

    def test_calls_post_with_configured_model(self):
        mock_resp = _make_ollama_response(self.LLM_TEXT)
        with patch("requests.post", return_value=mock_resp) as mock_post:
            generate_report(None, None, _make_fixer_report(),
                            batch_id="b", pass_number=1, model="mistral")
            payload = mock_post.call_args[1]["json"]
            assert payload["model"] == "mistral"

    def test_calls_post_with_stream_false(self):
        mock_resp = _make_ollama_response(self.LLM_TEXT)
        with patch("requests.post", return_value=mock_resp) as mock_post:
            generate_report(None, None, _make_fixer_report(), batch_id="b", pass_number=1)
            payload = mock_post.call_args[1]["json"]
            assert payload["stream"] is False

    def test_strips_whitespace_from_response(self):
        mock_resp = _make_ollama_response("  " + self.LLM_TEXT + "\n\n")
        with patch("requests.post", return_value=mock_resp):
            result = generate_report(None, None, _make_fixer_report(),
                                     batch_id="b", pass_number=1)
        assert result == self.LLM_TEXT

    def test_custom_host_passed_to_post(self):
        mock_resp = _make_ollama_response(self.LLM_TEXT)
        with patch("requests.post", return_value=mock_resp) as mock_post:
            generate_report(None, None, _make_fixer_report(),
                            batch_id="b", pass_number=1, host="http://myhost:11434")
            url = mock_post.call_args[0][0]
            assert "myhost" in url

    def test_none_monitor_report_no_exception(self):
        result = self._call(monitor=None)
        assert isinstance(result, str)

    def test_none_diagnosis_report_no_exception(self):
        result = self._call(diagnosis=None)
        assert isinstance(result, str)

    def test_batch_id_appears_in_prompt(self):
        mock_resp = _make_ollama_response(self.LLM_TEXT)
        with patch("requests.post", return_value=mock_resp) as mock_post:
            generate_report(None, None, _make_fixer_report(),
                            batch_id="MY_UNIQUE_BATCH_ID", pass_number=1)
            payload = mock_post.call_args[1]["json"]
            assert "MY_UNIQUE_BATCH_ID" in payload["prompt"]


# ─────────────────────────────────────────────────────────────
# TestFallbackBehavior
# ─────────────────────────────────────────────────────────────

class TestFallbackBehavior:
    """generate_report() falls back to rule-based on any Ollama failure."""

    def _call_with_error(self, exc):
        with patch("requests.post", side_effect=exc):
            return generate_report(
                _make_monitor_report(),
                _make_diagnosis_report(),
                _make_fixer_report(),
                batch_id="fb_test",
                pass_number=1,
            )

    def test_fallback_on_connection_error(self):
        result = self._call_with_error(requests.ConnectionError("refused"))
        assert isinstance(result, str)

    def test_fallback_on_timeout(self):
        result = self._call_with_error(requests.Timeout("timed out"))
        assert isinstance(result, str)

    def test_fallback_contains_rule_based_markers(self):
        result = self._call_with_error(requests.ConnectionError("refused"))
        # Rule-based output includes these section headers
        assert "[MONITOR]" in result or "LLM FALLBACK" in result

    def test_fallback_contains_fallback_header(self):
        result = self._call_with_error(requests.ConnectionError("refused"))
        assert "LLM FALLBACK" in result

    def test_fallback_does_not_raise(self):
        try:
            self._call_with_error(RuntimeError("unexpected crash"))
        except Exception as exc:
            pytest.fail(f"generate_report raised instead of falling back: {exc}")

    def test_fallback_on_empty_response(self):
        mock_resp = MagicMock(status_code=200)
        mock_resp.raise_for_status.return_value = None
        mock_resp.json.return_value = {"response": "", "done": True}
        with patch("requests.post", return_value=mock_resp):
            result = generate_report(
                _make_monitor_report(), _make_diagnosis_report(),
                _make_fixer_report(), batch_id="b", pass_number=1,
            )
        assert isinstance(result, str) and len(result) > 0

    def test_fallback_on_http_error(self):
        mock_resp = MagicMock(status_code=500)
        mock_resp.raise_for_status.side_effect = requests.HTTPError("500")
        with patch("requests.post", return_value=mock_resp):
            result = generate_report(
                _make_monitor_report(), _make_diagnosis_report(),
                _make_fixer_report(), batch_id="b", pass_number=1,
            )
        assert isinstance(result, str)

    def test_fallback_result_is_non_empty(self):
        result = self._call_with_error(requests.ConnectionError("refused"))
        assert len(result) > 10


# ─────────────────────────────────────────────────────────────
# TestReporterLLMNode
# ─────────────────────────────────────────────────────────────

class TestReporterLLMNode:
    """reporter_llm_node — same interface as reporter_node, LLM-backed."""

    LLM_TEXT = "All 200 rows were scanned. Two issues were detected and resolved."

    def _state(self, fixer_report=None, error=None, batch_id="b001", pass_number=1):
        base = make_initial_state(_make_clean_df(), _make_profile(),
                                  batch_id=batch_id)
        base["monitor_report"]   = _make_monitor_report()
        base["diagnosis_report"] = _make_diagnosis_report()
        base["fixer_report"]     = fixer_report
        base["pass_number"]      = pass_number
        if error:
            base["error"] = error
        return base

    def _run(self, state):
        mock_resp = _make_ollama_response(self.LLM_TEXT)
        with patch("requests.post", return_value=mock_resp):
            return reporter_llm_node(state)

    def test_returns_final_report_on_success(self):
        result = self._run(self._state(_make_fixer_report()))
        assert "final_report" in result

    def test_final_report_is_str(self):
        result = self._run(self._state(_make_fixer_report()))
        assert isinstance(result["final_report"], str)

    def test_prior_error_returns_empty_dict(self):
        state = self._state(_make_fixer_report(), error="upstream failure")
        result = reporter_llm_node(state)
        assert result == {}

    def test_fixer_report_none_returns_error(self):
        state = self._state(fixer_report=None)
        result = reporter_llm_node(state)
        assert "error" in result

    def test_no_error_on_success(self):
        result = self._run(self._state(_make_fixer_report()))
        assert "error" not in result

    def test_result_has_only_final_report_key(self):
        result = self._run(self._state(_make_fixer_report()))
        assert set(result.keys()) == {"final_report"}

    def test_llm_text_in_final_report(self):
        result = self._run(self._state(_make_fixer_report()))
        assert result["final_report"] == self.LLM_TEXT

    def test_batch_id_passed_through_prompt(self):
        mock_resp = _make_ollama_response(self.LLM_TEXT)
        with patch("requests.post", return_value=mock_resp) as mock_post:
            reporter_llm_node(self._state(_make_fixer_report(), batch_id="SPECIAL_BATCH"))
            payload = mock_post.call_args[1]["json"]
            assert "SPECIAL_BATCH" in payload["prompt"]

    def test_pass_number_in_prompt(self):
        mock_resp = _make_ollama_response(self.LLM_TEXT)
        with patch("requests.post", return_value=mock_resp) as mock_post:
            reporter_llm_node(self._state(_make_fixer_report(), pass_number=5))
            payload = mock_post.call_args[1]["json"]
            assert "5" in payload["prompt"]

    def test_fallback_still_sets_final_report(self):
        # Even when Ollama is down, the node should set final_report (via fallback)
        state = self._state(_make_fixer_report())
        with patch("requests.post", side_effect=requests.ConnectionError("refused")):
            result = reporter_llm_node(state)
        assert "final_report" in result
        assert isinstance(result["final_report"], str)


# ─────────────────────────────────────────────────────────────
# TestLLMGraphIntegration
# ─────────────────────────────────────────────────────────────

class TestLLMGraphIntegration:
    """make_reporter_llm_graph() — 4-node graph with LLM reporter node."""

    LLM_TEXT = "LLM graph integration test response."

    @pytest.fixture(scope="class")
    def result(self):
        mock_resp = _make_ollama_response(self.LLM_TEXT)
        with patch("requests.post", return_value=mock_resp):
            graph = make_reporter_llm_graph()
            state = make_initial_state(
                _make_clean_df(), _make_profile(),
                batch_id="llm_graph_test",
                allow_approval_override=True,
            )
            return graph.invoke(state)

    def test_graph_compiles(self):
        graph = make_reporter_llm_graph()
        assert graph is not None

    def test_returns_dict(self, result):
        assert isinstance(result, dict)

    def test_no_error(self, result):
        assert result.get("error") is None

    def test_final_report_present(self, result):
        assert "final_report" in result

    def test_final_report_is_str(self, result):
        assert isinstance(result["final_report"], str)

    def test_healed_df_present(self, result):
        assert result.get("healed_df") is not None

    def test_broken_batch_no_error(self):
        mock_resp = _make_ollama_response(self.LLM_TEXT)
        with patch("requests.post", return_value=mock_resp):
            graph = make_reporter_llm_graph()
            state = make_initial_state(
                _make_broken_df(), _make_profile(),
                batch_id="llm_broken_test",
                allow_approval_override=True,
            )
            result = graph.invoke(state)
        assert result.get("error") is None

    def test_fallback_graph_still_produces_report(self):
        # Ollama down — graph should still complete via fallback
        with patch("requests.post", side_effect=requests.ConnectionError("refused")):
            graph = make_reporter_llm_graph()
            state = make_initial_state(
                _make_clean_df(), _make_profile(),
                batch_id="fallback_graph_test",
                allow_approval_override=True,
            )
            result = graph.invoke(state)
        assert "final_report" in result
        assert isinstance(result["final_report"], str)
