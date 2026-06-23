"""
src/repair/fixer.py

Fixer — the deterministic repair engine in the self-healing pipeline.

Responsibilities:
  1. Consume the Diagnoser's action_plan (ordered list of diagnoses)
  2. Enforce the approval gate: fixes where requires_approval=True are held in
     the approval_queue and never applied automatically
  3. Execute each approved fix as a deterministic, side-effect-free DataFrame
     transformation
  4. Halt the pipeline immediately if a halt_pipeline strategy is encountered
  5. Return a fully structured repair report and the (possibly healed) DataFrame

Design:
  "LLM suggests, deterministic code executes."  The Fixer trusts the
  Diagnoser's fix_params exactly — no additional reasoning here.

  The same interface is preserved for the agent-wrapped Fixer in Week 3.

Supported fix strategies (mirrors the Diagnoser's _FIX_ORDER registry):
  rename_column          — rename a column using fix_params["from_col"/"to_col"]
  log_and_passthrough    — no transformation; log for audit
  halt_pipeline          — abort; add to approval_queue with critical severity
  replace_encoded_nulls  — replace na-strings with NaN
  impute_median          — fill NaN with column median
  impute_mode            — fill NaN with column mode
  drop_rows              — drop rows where column is null
  strip_currency_symbols — strip $, £, etc. and cast to float
  strip_units_suffix     — extract numeric prefix from strings like "3 miles"
  coerce_to_numeric      — pd.to_numeric(errors='coerce')
  clamp_to_min           — clip values below the business minimum
  clamp_to_max           — clip values above the business maximum
  clamp_both             — clip both bounds
  log_advisory           — statistical advisory; no transformation

Output schema (returned by fix()):
{
    "batch_id":     str,
    "timestamp":    str (ISO 8601),
    "halted":       bool,          # True if halt_pipeline was triggered
    "halt_reason":  str | None,
    "repairs": [
        {
            "issue_index":   int,
            "column":        str,
            "fix_strategy":  str,
            "fix_params":    dict,
            "status":        str,  # "applied" | "skipped_approval" | "skipped_halt"
                                   # | "advisory" | "failed"
            "rows_affected": int,
            "notes":         str,
            "error":         str | None
        }
    ],
    "approval_queue": [            # diagnoses held for human review
        { full diagnosis dict }
    ],
    "summary": {
        "total":            int,
        "applied":          int,
        "skipped_approval": int,
        "skipped_halt":     int,
        "advisory":         int,
        "failed":           int,
        "columns_repaired": [str]
    }
}
"""

from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd


# ─────────────────────────────────────────────
# Encoded-null string catalogue  (mirrors null_detector)
# ─────────────────────────────────────────────

_ENCODED_NULL_STRINGS: frozenset[str] = frozenset({
    "n/a", "na", "null", "none", "nil", "missing",
    "nan", "unknown", "--", "-", "not available",
    "not applicable", "#n/a", "#null!", "n.a.", "",
})

_CURRENCY_SYMBOLS: list[str] = ["$", "£", "€", "¥"]

_UNITS_RE = re.compile(
    r"^\s*([\d,]+\.?\d*)\s*"
    r"(?:miles?|km|mi|pax|passengers?|usd|gbp|eur|units?|hrs?|hours?|"
    r"mins?|seconds?|secs?|lbs?|kg|g)\s*$",
    re.IGNORECASE,
)


# ─────────────────────────────────────────────
# Individual fix functions
# ─────────────────────────────────────────────

def _apply_rename_column(df: pd.DataFrame, params: dict) -> tuple[pd.DataFrame, int, str]:
    from_col = params["from_col"]
    to_col   = params["to_col"]
    if from_col not in df.columns:
        return df, 0, f"Column '{from_col}' not found — rename skipped."
    df = df.rename(columns={from_col: to_col})
    return df, len(df), f"Renamed '{from_col}' → '{to_col}'."


def _apply_replace_encoded_nulls(df: pd.DataFrame, params: dict) -> tuple[pd.DataFrame, int, str]:
    col = params["column"]
    if col not in df.columns:
        return df, 0, f"Column '{col}' not found."

    mask = df[col].apply(
        lambda v: isinstance(v, str) and v.strip().lower() in _ENCODED_NULL_STRINGS
    )
    count = int(mask.sum())
    if count > 0:
        df = df.copy()
        df.loc[mask, col] = np.nan
        # If a target dtype was specified, attempt cast
        cast_to = params.get("then_cast_to")
        if cast_to:
            try:
                df[col] = pd.to_numeric(df[col], errors="coerce")
            except Exception:
                pass
    return df, count, f"Replaced {count:,} encoded null strings in '{col}' with NaN."


def _apply_impute_median(df: pd.DataFrame, params: dict) -> tuple[pd.DataFrame, int, str]:
    col = params["column"]
    if col not in df.columns:
        return df, 0, f"Column '{col}' not found."

    numeric = pd.to_numeric(df[col], errors="coerce")
    null_mask = numeric.isna()
    count = int(null_mask.sum())
    if count > 0:
        median_val = float(numeric.median())
        df = df.copy()
        df[col] = numeric
        df.loc[null_mask, col] = median_val
        return df, count, f"Imputed {count:,} nulls in '{col}' with median={median_val:.4f}."
    return df, 0, f"No nulls found in '{col}' — nothing to impute."


def _apply_impute_mode(df: pd.DataFrame, params: dict) -> tuple[pd.DataFrame, int, str]:
    col = params["column"]
    if col not in df.columns:
        return df, 0, f"Column '{col}' not found."

    null_mask = df[col].isna()
    count = int(null_mask.sum())
    if count > 0:
        mode_series = df[col].mode()
        if mode_series.empty:
            return df, 0, f"Could not compute mode for '{col}'."
        mode_val = mode_series.iloc[0]
        df = df.copy()
        df.loc[null_mask, col] = mode_val
        return df, count, f"Imputed {count:,} nulls in '{col}' with mode={mode_val!r}."
    return df, 0, f"No nulls found in '{col}' — nothing to impute."


def _apply_drop_rows(df: pd.DataFrame, params: dict) -> tuple[pd.DataFrame, int, str]:
    col       = params["column"]
    condition = params.get("condition", "is_null")
    if col not in df.columns:
        return df, 0, f"Column '{col}' not found."

    if condition == "is_null":
        mask = df[col].isna()
    else:
        mask = df[col].isna()  # fallback

    count = int(mask.sum())
    if count > 0:
        df = df[~mask].reset_index(drop=True)
        return df, count, f"Dropped {count:,} rows where '{col}' is null."
    return df, 0, f"No null rows found in '{col}' — nothing dropped."


def _apply_strip_currency_symbols(df: pd.DataFrame, params: dict) -> tuple[pd.DataFrame, int, str]:
    col     = params["column"]
    symbols = params.get("symbols", _CURRENCY_SYMBOLS)
    if col not in df.columns:
        return df, 0, f"Column '{col}' not found."

    def _strip(val: object) -> object:
        if not isinstance(val, str):
            return val
        s = val.strip()
        for sym in symbols:
            s = s.replace(sym, "")
        s = s.replace(",", "").strip()
        try:
            return float(s)
        except ValueError:
            return np.nan

    original = df[col].copy()
    df = df.copy()
    df[col] = df[col].apply(_strip)
    count = int((original.apply(lambda v: isinstance(v, str))).sum())
    return df, count, f"Stripped currency symbols from {count:,} values in '{col}', cast to float."


def _apply_strip_units_suffix(df: pd.DataFrame, params: dict) -> tuple[pd.DataFrame, int, str]:
    col = params["column"]
    if col not in df.columns:
        return df, 0, f"Column '{col}' not found."

    def _extract(val: object) -> object:
        if not isinstance(val, str):
            return val
        m = _UNITS_RE.match(val.strip())
        if m:
            try:
                return float(m.group(1).replace(",", ""))
            except ValueError:
                return np.nan
        try:
            return float(val.replace(",", ""))
        except ValueError:
            return np.nan

    original = df[col].copy()
    df = df.copy()
    df[col] = df[col].apply(_extract)
    count = int((original.apply(lambda v: isinstance(v, str))).sum())
    return df, count, f"Extracted numeric prefix from {count:,} unit-suffixed values in '{col}'."


def _apply_coerce_to_numeric(df: pd.DataFrame, params: dict) -> tuple[pd.DataFrame, int, str]:
    col = params["column"]
    if col not in df.columns:
        return df, 0, f"Column '{col}' not found."

    before_nulls = int(df[col].isna().sum())
    df = df.copy()
    df[col] = pd.to_numeric(df[col], errors="coerce")
    after_nulls  = int(df[col].isna().sum())
    coerced = after_nulls - before_nulls
    return df, coerced, (
        f"Coerced '{col}' to numeric (errors→NaN). "
        f"{coerced:,} values could not be parsed and were set to NaN."
    )


def _apply_clamp_to_min(df: pd.DataFrame, params: dict) -> tuple[pd.DataFrame, int, str]:
    col       = params["column"]
    min_value = params.get("min_value")
    if col not in df.columns or min_value is None:
        return df, 0, f"Column '{col}' not found or min_value missing."

    numeric = pd.to_numeric(df[col], errors="coerce")
    mask = numeric < min_value
    count = int(mask.sum())
    if count > 0:
        df = df.copy()
        df[col] = numeric.clip(lower=min_value)
        return df, count, f"Clamped {count:,} values in '{col}' below {min_value} → {min_value}."
    return df, 0, f"No values below {min_value} in '{col}'."


def _apply_clamp_to_max(df: pd.DataFrame, params: dict) -> tuple[pd.DataFrame, int, str]:
    col       = params["column"]
    max_value = params.get("max_value")
    if col not in df.columns or max_value is None:
        return df, 0, f"Column '{col}' not found or max_value missing."

    numeric = pd.to_numeric(df[col], errors="coerce")
    mask = numeric > max_value
    count = int(mask.sum())
    if count > 0:
        df = df.copy()
        df[col] = numeric.clip(upper=max_value)
        return df, count, f"Clamped {count:,} values in '{col}' above {max_value} → {max_value}."
    return df, 0, f"No values above {max_value} in '{col}'."


def _apply_clamp_both(df: pd.DataFrame, params: dict) -> tuple[pd.DataFrame, int, str]:
    col       = params["column"]
    min_value = params.get("min_value")
    max_value = params.get("max_value")
    if col not in df.columns:
        return df, 0, f"Column '{col}' not found."

    numeric = pd.to_numeric(df[col], errors="coerce")
    mask = (numeric < min_value) | (numeric > max_value)
    count = int(mask.sum())
    if count > 0:
        df = df.copy()
        df[col] = numeric.clip(lower=min_value, upper=max_value)
        return df, count, (
            f"Clamped {count:,} values in '{col}' to [{min_value}, {max_value}]."
        )
    return df, 0, f"No out-of-range values in '{col}'."


# ─────────────────────────────────────────────
# Strategy dispatcher
# ─────────────────────────────────────────────

_STRATEGY_DISPATCH: dict[str, Any] = {
    "rename_column":          _apply_rename_column,
    "replace_encoded_nulls":  _apply_replace_encoded_nulls,
    "impute_median":          _apply_impute_median,
    "impute_mode":            _apply_impute_mode,
    "drop_rows":              _apply_drop_rows,
    "strip_currency_symbols": _apply_strip_currency_symbols,
    "strip_units_suffix":     _apply_strip_units_suffix,
    "coerce_to_numeric":      _apply_coerce_to_numeric,
    "clamp_to_min":           _apply_clamp_to_min,
    "clamp_to_max":           _apply_clamp_to_max,
    "clamp_both":             _apply_clamp_both,
}

# Strategies that produce no DataFrame transformation
_NO_OP_STRATEGIES: frozenset[str] = frozenset({"log_and_passthrough", "log_advisory"})
_HALT_STRATEGY: str = "halt_pipeline"


# ─────────────────────────────────────────────
# Main entry point
# ─────────────────────────────────────────────

def fix(
    df: pd.DataFrame,
    diagnosis_report: dict,
    allow_approval_override: bool = False,
) -> tuple[pd.DataFrame, dict]:
    """
    Apply deterministic fixes from a Diagnoser report.

    Args:
        df:                      The DataFrame to repair (will not be mutated)
        diagnosis_report:        Output of diagnoser.diagnose()
        allow_approval_override: If True, apply fixes even if requires_approval=True.
                                 Use ONLY in automated test harnesses, never in production.

    Returns:
        (healed_df, repair_report)
          healed_df    — DataFrame after all approved fixes applied in action_plan order
          repair_report — structured report (see module docstring for schema)
    """
    batch_id  = diagnosis_report.get("batch_id", "unknown")
    timestamp = datetime.now(timezone.utc).isoformat()
    action_plan: list[dict] = diagnosis_report.get("action_plan", [])

    out         = df.copy()
    repairs:    list[dict] = []
    approval_queue: list[dict] = []
    halted      = False
    halt_reason: str | None = None

    for diag in action_plan:
        strategy        = diag["fix_strategy"]
        params          = diag["fix_params"]
        requires_appr   = diag["requires_approval"]
        issue_idx       = diag["issue_index"]
        col             = diag["column"]

        # ── HALT immediately — no further fixes applied ──
        if strategy == _HALT_STRATEGY:
            halt_reason = params.get("reason", f"Column '{col}' absent — pipeline halted.")
            halted      = True
            approval_queue.append(diag)
            repairs.append({
                "issue_index":   issue_idx,
                "column":        col,
                "fix_strategy":  strategy,
                "fix_params":    params,
                "status":        "skipped_halt",
                "rows_affected": 0,
                "notes":         halt_reason,
                "error":         None,
            })
            break

        # ── ADVISORY — no transformation ──
        if strategy in _NO_OP_STRATEGIES:
            repairs.append({
                "issue_index":   issue_idx,
                "column":        col,
                "fix_strategy":  strategy,
                "fix_params":    params,
                "status":        "advisory",
                "rows_affected": 0,
                "notes":         diag.get("notes", "Advisory — no action taken."),
                "error":         None,
            })
            continue

        # ── APPROVAL GATE ──
        if requires_appr and not allow_approval_override:
            approval_queue.append(diag)
            repairs.append({
                "issue_index":   issue_idx,
                "column":        col,
                "fix_strategy":  strategy,
                "fix_params":    params,
                "status":        "skipped_approval",
                "rows_affected": 0,
                "notes":         (
                    f"Fix held for human approval (confidence={diag['confidence']:.0%}). "
                    f"Added to approval_queue."
                ),
                "error":         None,
            })
            continue

        # ── APPLY FIX ──
        fn = _STRATEGY_DISPATCH.get(strategy)
        if fn is None:
            repairs.append({
                "issue_index":   issue_idx,
                "column":        col,
                "fix_strategy":  strategy,
                "fix_params":    params,
                "status":        "failed",
                "rows_affected": 0,
                "notes":         f"No handler registered for strategy '{strategy}'.",
                "error":         f"UnknownStrategy: {strategy}",
            })
            continue

        try:
            out, rows_affected, notes = fn(out, params)
            repairs.append({
                "issue_index":   issue_idx,
                "column":        col,
                "fix_strategy":  strategy,
                "fix_params":    params,
                "status":        "applied",
                "rows_affected": rows_affected,
                "notes":         notes,
                "error":         None,
            })
        except Exception as exc:
            repairs.append({
                "issue_index":   issue_idx,
                "column":        col,
                "fix_strategy":  strategy,
                "fix_params":    params,
                "status":        "failed",
                "rows_affected": 0,
                "notes":         f"Fix raised an exception: {exc}",
                "error":         repr(exc),
            })

    # ── Summary ──
    status_counts: dict[str, int] = {
        "applied": 0, "skipped_approval": 0, "skipped_halt": 0,
        "advisory": 0, "failed": 0,
    }
    for r in repairs:
        status_counts[r["status"]] = status_counts.get(r["status"], 0) + 1

    cols_repaired = sorted({
        r["column"] for r in repairs if r["status"] == "applied"
    })

    repair_report = {
        "batch_id":       batch_id,
        "timestamp":      timestamp,
        "halted":         halted,
        "halt_reason":    halt_reason,
        "repairs":        repairs,
        "approval_queue": approval_queue,
        "summary": {
            "total":            len(repairs),
            **status_counts,
            "columns_repaired": cols_repaired,
        },
    }

    return out, repair_report


# ─────────────────────────────────────────────
# Pretty printer
# ─────────────────────────────────────────────

def print_report(report: dict) -> None:
    """Print a human-readable repair report."""
    s = report["summary"]
    halted_str = "  ⛔ PIPELINE HALTED" if report["halted"] else ""

    print(f"\n{'='*70}")
    print(f"  Repair Report — {report['batch_id']}{halted_str}")
    print(f"  Applied          : {s['applied']}")
    print(f"  Skipped (approval): {s['skipped_approval']}")
    print(f"  Advisory (no-op) : {s['advisory']}")
    print(f"  Failed           : {s['failed']}")
    if s["columns_repaired"]:
        print(f"  Columns repaired : {', '.join(s['columns_repaired'])}")
    if report["halted"]:
        print(f"  Halt reason      : {report['halt_reason']}")
    print(f"{'='*70}")

    status_icon = {
        "applied":          "✅",
        "skipped_approval": "🔒",
        "skipped_halt":     "⛔",
        "advisory":         "📋",
        "failed":           "❌",
    }

    for r in report["repairs"]:
        icon = status_icon.get(r["status"], "•")
        print(f"\n  {icon} [{r['status'].upper():18}] {r['column']}")
        print(f"      strategy      : {r['fix_strategy']}")
        if r["rows_affected"]:
            print(f"      rows affected : {r['rows_affected']:,}")
        print(f"      notes         : {r['notes'][:120]}")
        if r["error"]:
            print(f"      error         : {r['error']}")

    if report["approval_queue"]:
        print(f"\n  🔒 Approval queue ({len(report['approval_queue'])} items):")
        for d in report["approval_queue"]:
            print(f"      [{d['severity'].upper():8}] {d['column']}  "
                  f"→ {d['fix_strategy']}  (confidence={d['confidence']:.0%})")
            print(f"        {d['notes'][:100]}")
