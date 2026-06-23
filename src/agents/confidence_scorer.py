"""
src/agents/confidence_scorer.py

Dynamic Confidence Scorer — Day 10 deliverable.

Replaces hardcoded confidence constants in the Diagnoser with a principled,
multi-factor scoring model.  Every score comes with a breakdown so the
reasoning is auditable (key interview talking point: safety-first design).

Scoring model (additive, clamped to [0.0, 1.0]):
─────────────────────────────────────────────────
  score = base_reversibility
        + severity_delta
        + pct_affected_delta
        + detector_reliability_delta

Factor 1 — Fix reversibility (base score)
  Each fix strategy has an inherent safety level.
  Reversible ops (rename, replace, cast) start high.
  Destructive ops (drop_rows) start low.
  No-ops / advisory start at 1.0 — they never need approval.

Factor 2 — Severity modifier
  More severe issues are more clearly real → higher confidence to fix.
  critical: +0.04  high: +0.02  medium: 0.00  low: −0.04

Factor 3 — Affected-row percentage modifier
  Systematic corruption (many rows) → clearly real, fix confidently.
  Tiny fraction → could be noise, lower confidence.
  >20 %: +0.03  5–20 %: +0.01  1–5 %: 0.00  <1 %: −0.03

Factor 4 — Detector reliability modifier
  schema_detection is deterministic and very reliable (+0.04).
  outlier_detection has higher false-positive potential (−0.02).

Output of score():
{
    "score":     float,   # 0.0 – 1.0, two decimal places
    "breakdown": {
        "base_reversibility":       float,
        "severity_delta":           float,
        "pct_affected_delta":       float,
        "detector_reliability_delta": float,
    },
    "requires_approval": bool,    # True  if score < APPROVAL_THRESHOLD
    "reasoning":         str,     # Human-readable one-liner
}
"""

from __future__ import annotations

# ─────────────────────────────────────────────
# Approval threshold (mirrors diagnoser.py)
# ─────────────────────────────────────────────

APPROVAL_THRESHOLD: float = 0.85


# ─────────────────────────────────────────────
# Factor 1 — Fix reversibility (base scores)
# ─────────────────────────────────────────────

_REVERSIBILITY: dict[str, float] = {
    # Advisory / no-data-change — always safe
    "log_and_passthrough": 1.00,
    "log_advisory":        1.00,
    "halt_pipeline":       1.00,   # safety stop, not a repair

    # Schema / structural — fully reversible
    "rename_column":       0.92,

    # Null / encoding — very safe, no information lost
    "replace_encoded_nulls": 0.93,

    # Type coercion — safe, can always recast
    "strip_currency_symbols": 0.93,
    "strip_units_suffix":     0.93,
    "coerce_to_numeric":      0.90,

    # Imputation — reversible in principle, small info loss
    "impute_median":       0.84,
    "impute_mode":         0.83,

    # Range clamping — modifies values, harder to undo
    "clamp_to_min":        0.78,
    "clamp_to_max":        0.78,
    "clamp_both":          0.76,

    # Row deletion — irreversible
    "drop_rows":           0.62,
}

# ─────────────────────────────────────────────
# Factor 2 — Severity modifier
# ─────────────────────────────────────────────

_SEVERITY_DELTA: dict[str, float] = {
    "critical": +0.04,
    "high":     +0.02,
    "medium":    0.00,
    "low":      -0.04,
}

# ─────────────────────────────────────────────
# Factor 3 — Affected-row percentage modifier
# ─────────────────────────────────────────────

def _pct_delta(pct: float) -> float:
    """Return the affected-row-pct modifier."""
    if pct > 20:
        return +0.03   # systematic — clearly real
    if pct > 5:
        return +0.01
    if pct >= 1:
        return 0.00
    return -0.03       # tiny fraction — might be noise


# ─────────────────────────────────────────────
# Factor 4 — Detector reliability modifier
# ─────────────────────────────────────────────

_DETECTOR_DELTA: dict[str, float] = {
    "schema_detection":    +0.04,  # deterministic column comparison
    "null_detection":      +0.02,  # straightforward NaN check
    "type_error_detection": +0.02, # string pattern matching, reliable
    "duplicate_detection": +0.01,  # exact hash comparison
    "outlier_detection":   -0.02,  # statistical — higher FP rate
    "unknown":              0.00,
}


# ─────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────

def score(
    fix_strategy:  str,
    severity:      str,
    pct_affected:  float,
    detector:      str,
) -> dict:
    """
    Compute a dynamic confidence score for a proposed repair.

    Args:
        fix_strategy:  Name of the fix strategy (e.g., "impute_median")
        severity:      Detected issue severity ("low"|"medium"|"high"|"critical")
        pct_affected:  Percentage of rows affected (0.0–100.0)
        detector:      Which detector raised the issue (e.g., "null_detection")

    Returns:
        dict with keys: score, breakdown, requires_approval, reasoning
    """
    base  = _REVERSIBILITY.get(fix_strategy, 0.70)
    s_d   = _SEVERITY_DELTA.get(severity, 0.00)
    p_d   = _pct_delta(pct_affected)
    det_d = _DETECTOR_DELTA.get(detector, 0.00)

    raw   = base + s_d + p_d + det_d
    final = round(max(0.0, min(1.0, raw)), 4)

    needs_approval = final < APPROVAL_THRESHOLD

    # Build one-line reasoning
    parts = [f"base={base:.2f} ({fix_strategy})"]
    if s_d:
        parts.append(f"severity={s_d:+.2f} ({severity})")
    if p_d:
        parts.append(f"pct={p_d:+.2f} ({pct_affected:.1f}% rows)")
    if det_d:
        parts.append(f"detector={det_d:+.2f} ({detector})")
    reasoning = "  →  " + "  +  ".join(parts) + f"  =  {final:.4f}"
    if needs_approval:
        reasoning += "  ⚠️  HELD (below threshold)"

    return {
        "score":     final,
        "breakdown": {
            "base_reversibility":          base,
            "severity_delta":              s_d,
            "pct_affected_delta":          p_d,
            "detector_reliability_delta":  det_d,
        },
        "requires_approval": needs_approval,
        "reasoning":         reasoning,
    }


def score_all(
    diagnoses: list[dict],
) -> list[dict]:
    """
    Score a list of diagnosis dicts (as produced by diagnoser.diagnose()).
    Returns the same list with 'confidence', 'confidence_breakdown',
    'requires_approval', and 'confidence_reasoning' fields updated in-place.

    Safe to call on an already-scored list — values are overwritten.
    """
    for d in diagnoses:
        result = score(
            fix_strategy  = d.get("fix_strategy",  "log_advisory"),
            severity      = d.get("severity",       "medium"),
            pct_affected  = d.get("pct_affected",   0.0),
            detector      = d.get("detector",       "unknown"),
        )
        d["confidence"]           = result["score"]
        d["confidence_breakdown"] = result["breakdown"]
        d["requires_approval"]    = result["requires_approval"]
        d["confidence_reasoning"] = result["reasoning"]
    return diagnoses


# ─────────────────────────────────────────────
# Convenience: approval queue filter
# ─────────────────────────────────────────────

def split_by_approval(
    diagnoses: list[dict],
) -> tuple[list[dict], list[dict]]:
    """
    Split a list of scored diagnoses into (auto_apply, held_for_approval).
    Assumes score_all() has already been called.
    """
    auto  = [d for d in diagnoses if not d.get("requires_approval", True)]
    held  = [d for d in diagnoses if     d.get("requires_approval", True)]
    return auto, held
