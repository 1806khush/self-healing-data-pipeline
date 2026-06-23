"""
src/agents/reporter_llm.py

LLM-backed Reporter — drop-in replacement for src/agents/reporter.py.

Calls a local Ollama instance to generate a conversational plain-English
healing summary.  Falls back to the rule-based reporter.generate_report()
when Ollama is unavailable, so the pipeline always produces a report.

Public interface (identical to reporter.py):
    generate_report(
        monitor_report, diagnosis_report, fixer_report,
        *, batch_id, pass_number
    ) -> str

Additional utilities:
    is_ollama_available(host)  → bool
    _build_prompt(...)         → str   (exposed for testing)

Configuration (via environment variables):
    OLLAMA_HOST  — default "http://localhost:11434"
    OLLAMA_MODEL — default "llama3.2"

Swap-in example:
    # reporter_agent.py already calls reporter.generate_report().
    # To use the LLM version, replace that import:
    #
    #   from src.agents import reporter_llm as reporter
    #   text = reporter.generate_report(...)
    #
    # Or call make_reporter_llm_graph() which wires reporter_llm_node.

Design:
    • Prompt is structured but concise — feeds key numbers directly so the
      LLM doesn't need to parse raw JSON.
    • stream=False for simplicity; a streaming version can be added in Day 23.
    • Timeout is 30 s; configurable via OLLAMA_TIMEOUT env var.
    • Fallback is seamless — callers never see an exception.
"""

from __future__ import annotations

import os

import requests

from src.agents import reporter as _rule_reporter   # fallback

# ─────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────

OLLAMA_HOST:  str = os.getenv("OLLAMA_HOST",  "http://localhost:11434")
OLLAMA_MODEL: str = os.getenv("OLLAMA_MODEL", "llama3.2")
TIMEOUT_SECS: int = int(os.getenv("OLLAMA_TIMEOUT", "30"))


# ─────────────────────────────────────────────────────────────
# Availability check
# ─────────────────────────────────────────────────────────────

def is_ollama_available(host: str = OLLAMA_HOST) -> bool:
    """
    Return True if an Ollama instance is reachable at *host*.

    Hits the /api/tags endpoint (lightweight list-models call).
    Never raises — any exception returns False.

    Args:
        host: Base URL of the Ollama server, e.g. "http://localhost:11434".

    Returns:
        True if the server responded with HTTP 200, False otherwise.
    """
    try:
        response = requests.get(f"{host}/api/tags", timeout=3)
        return response.status_code == 200
    except Exception:  # noqa: BLE001
        return False


# ─────────────────────────────────────────────────────────────
# Prompt builder (exposed for testing)
# ─────────────────────────────────────────────────────────────

def _build_prompt(
    monitor_report:   dict | None,
    diagnosis_report: dict | None,
    fixer_report:     dict | None,
    *,
    batch_id:    str = "unknown",
    pass_number: int = 1,
) -> str:
    """
    Build the structured prompt sent to the LLM.

    Extracts key numbers from each report dict and assembles them into a
    concise context block followed by a generation instruction.

    Args:
        monitor_report:   Monitor node output (may be None).
        diagnosis_report: Diagnoser node output (may be None).
        fixer_report:     Fixer node output (may be None).
        batch_id:         Batch identifier.
        pass_number:      Current pipeline iteration.

    Returns:
        A plain-text prompt string ready to send to Ollama.
    """
    # ── Monitor ──────────────────────────────────────────────
    mon      = monitor_report or {}
    iss_sum  = mon.get("issue_summary", {})
    total_rows   = mon.get("total_rows", "unknown")
    total_issues = iss_sum.get("total", 0)
    high         = iss_sum.get("high",   0)
    medium       = iss_sum.get("medium", 0)
    low          = iss_sum.get("low",    0)

    # ── Diagnoser ─────────────────────────────────────────────
    diag     = diagnosis_report or {}
    diag_sum = diag.get("summary", {})
    total_diag = diag_sum.get("total_diagnoses",    0)
    auto_apply = diag_sum.get("auto_apply",         0)
    req_appr   = diag_sum.get("requires_approval",  0)

    # ── Fixer ─────────────────────────────────────────────────
    fix     = fixer_report or {}
    fix_sum = fix.get("summary", {})
    applied  = fix_sum.get("applied",          0)
    skipped  = fix_sum.get("skipped_approval", 0)
    advisory = fix_sum.get("advisory",         0)
    cols     = fix_sum.get("columns_repaired", [])
    halted   = fix.get("halted", False)

    cols_str = ", ".join(cols) if cols else "none"

    return (
        "You are a data quality analyst summarising an automated self-healing "
        "data pipeline run. Write a concise 3-4 sentence plain-English summary "
        "of what happened. Be direct and professional. Do NOT use bullet points "
        "or section headers.\n\n"
        f"Batch: {batch_id}  |  Pass: {pass_number}\n\n"
        "--- Monitor ---\n"
        f"Rows scanned: {total_rows}\n"
        f"Issues detected: {total_issues}  "
        f"(HIGH={high}, MEDIUM={medium}, LOW={low})\n\n"
        "--- Diagnoser ---\n"
        f"Diagnoses: {total_diag}  "
        f"(auto-apply={auto_apply}, requires-approval={req_appr})\n\n"
        "--- Fixer ---\n"
        f"Repairs applied: {applied}\n"
        f"Held for approval: {skipped}\n"
        f"Advisories (no action): {advisory}\n"
        f"Columns repaired: {cols_str}\n"
        f"Pipeline halted: {halted}\n\n"
        "Summary:"
    )


# ─────────────────────────────────────────────────────────────
# LLM report generation
# ─────────────────────────────────────────────────────────────

def generate_report(
    monitor_report:   dict | None,
    diagnosis_report: dict | None,
    fixer_report:     dict | None,
    *,
    batch_id:    str = "unknown",
    pass_number: int = 1,
    host:        str = OLLAMA_HOST,
    model:       str = OLLAMA_MODEL,
) -> str:
    """
    Generate a plain-English healing summary via a local LLM (Ollama).

    Sends a structured prompt to the Ollama /api/generate endpoint and
    returns the model's response.  Falls back to the rule-based
    reporter.generate_report() if Ollama is unreachable or returns an
    empty response — callers always receive a valid string.

    Args:
        monitor_report:   Output of monitor_node (may be None on error).
        diagnosis_report: Output of diagnoser_node (may be None on error).
        fixer_report:     Output of fixer_node (required by the node, but
                          this function handles None defensively).
        batch_id:         Batch identifier to embed in the prompt.
        pass_number:      Pipeline iteration number.
        host:             Ollama base URL (default: OLLAMA_HOST env / localhost).
        model:            Model name (default: OLLAMA_MODEL env / llama3.2).

    Returns:
        LLM-generated plain-text summary, or rule-based fallback on error.
    """
    prompt = _build_prompt(
        monitor_report, diagnosis_report, fixer_report,
        batch_id=batch_id, pass_number=pass_number,
    )

    try:
        response = requests.post(
            f"{host}/api/generate",
            json={"model": model, "prompt": prompt, "stream": False},
            timeout=TIMEOUT_SECS,
        )
        response.raise_for_status()
        data     = response.json()
        llm_text = data.get("response", "").strip()

        if not llm_text:
            raise ValueError("Ollama returned an empty response")

        return llm_text

    except Exception as exc:  # noqa: BLE001
        # Always fall back — pipeline must not stall due to LLM unavailability
        return _fallback(
            monitor_report, diagnosis_report, fixer_report,
            batch_id=batch_id, pass_number=pass_number, reason=exc,
        )


# ─────────────────────────────────────────────────────────────
# Internal fallback
# ─────────────────────────────────────────────────────────────

def _fallback(
    monitor_report:   dict | None,
    diagnosis_report: dict | None,
    fixer_report:     dict | None,
    *,
    batch_id:    str,
    pass_number: int,
    reason:      Exception,
) -> str:
    """
    Return the rule-based report with a one-line fallback header.

    Args:
        reason: The exception that triggered the fallback.

    Returns:
        Rule-based report string prefixed with a [LLM FALLBACK] notice.
    """
    rule_based = _rule_reporter.generate_report(
        monitor_report, diagnosis_report, fixer_report,
        batch_id=batch_id, pass_number=pass_number,
    )
    header = f"[LLM FALLBACK — {type(reason).__name__}: {reason}]\n"
    return header + rule_based
