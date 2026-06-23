"""
src/utils/injector.py

BugInjector — controllable, repeatable data corruption for testing.

Each injection method:
  - Takes a DataFrame and returns (corrupted_df, manifest_entry)
  - Is seed-reproducible
  - Targets exactly the check in rules.py that should catch it

inject_nulls       → caught by check_null_rates
inject_type_errors → caught by check_dtypes
inject_outliers    → caught by check_value_ranges
inject_schema_drift→ caught by check_schema

Usage:
    injector = BugInjector(seed=42)
    broken_df, manifest = injector.inject_all(clean_df, config)
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd


class BugInjector:
    """Injects controllable, repeatable bugs into a clean DataFrame."""

    def __init__(self, seed: int = 42):
        self.seed = seed
        self.rng  = np.random.default_rng(seed)
        self._log: list[dict] = []

    # ─────────────────────────────────────────────
    # 1. NULL INJECTION
    # ─────────────────────────────────────────────

    def inject_nulls(
        self,
        df: pd.DataFrame,
        columns: dict[str, float],
    ) -> tuple[pd.DataFrame, dict]:
        """
        Inject nulls into specified columns at given rates.

        Args:
            df:      Clean DataFrame
            columns: {column_name: null_rate}  e.g. {"fare_amount": 0.15}

        Returns:
            (corrupted_df, manifest)
        """
        out = df.copy()
        details = []

        for col, rate in columns.items():
            if col not in out.columns:
                continue
            n_inject = int(len(out) * rate)
            idx = self.rng.choice(len(out), size=n_inject, replace=False)
            out.loc[idx, col] = np.nan
            details.append({
                "column":       col,
                "null_rate":    rate,
                "rows_injected": n_inject,
            })

        manifest = {
            "injection_type": "nulls",
            "details":        details,
            "total_rows_affected": sum(d["rows_injected"] for d in details),
        }
        self._log.append(manifest)
        return out, manifest

    # ─────────────────────────────────────────────
    # 2. TYPE ERROR INJECTION
    # ─────────────────────────────────────────────

    def inject_type_errors(
        self,
        df: pd.DataFrame,
        columns: dict[str, str],
        rate: float = 0.20,
    ) -> tuple[pd.DataFrame, dict]:
        """
        Corrupt numeric columns by casting to object dtype and inserting
        dirty string values for a fraction of rows.

        error_type options:
            "dollar"    → "$12.50"  (currency prefix)
            "units"     → "1.5 miles" / "3 pax"
            "na_string" → "N/A", "null", "missing"
            "mixed"     → random mix of the above

        Args:
            df:      Clean DataFrame
            columns: {column_name: error_type}
            rate:    fraction of rows to corrupt per column

        Returns:
            (corrupted_df, manifest)
        """
        out = df.copy()
        details = []

        NA_STRINGS  = ["N/A", "null", "missing", "n/a", "NaN", "NULL", "--"]
        UNIT_SUFFIX = {
            "trip_distance":        " miles",
            "passenger_count":      " pax",
            "fare_amount":          " USD",
            "total_amount":         " USD",
            "tip_amount":           " USD",
        }

        for col, error_type in columns.items():
            if col not in out.columns:
                continue

            n_inject = int(len(out) * rate)
            idx = self.rng.choice(len(out), size=n_inject, replace=False)

            # Cast column to object so it can hold mixed types
            out[col] = out[col].astype(object)

            if error_type == "dollar":
                out.loc[idx, col] = out.loc[idx, col].apply(
                    lambda v: f"${float(v):.2f}" if pd.notna(v) else v
                )
            elif error_type == "units":
                suffix = UNIT_SUFFIX.get(col, " units")
                out.loc[idx, col] = out.loc[idx, col].apply(
                    lambda v: f"{float(v):.2f}{suffix}" if pd.notna(v) else v
                )
            elif error_type == "na_string":
                na_choices = self.rng.choice(NA_STRINGS, size=n_inject)
                out.loc[idx, col] = na_choices
            elif error_type == "mixed":
                # Split idx into thirds: dollar, units, na_string
                third = n_inject // 3
                suffix = UNIT_SUFFIX.get(col, " units")
                out.loc[idx[:third], col] = out.loc[idx[:third], col].apply(
                    lambda v: f"${float(v):.2f}" if pd.notna(v) else v
                )
                out.loc[idx[third:2*third], col] = out.loc[idx[third:2*third], col].apply(
                    lambda v: f"{float(v):.2f}{suffix}" if pd.notna(v) else v
                )
                na_choices = self.rng.choice(NA_STRINGS, size=len(idx[2*third:]))
                out.loc[idx[2*third:], col] = na_choices

            details.append({
                "column":        col,
                "error_type":    error_type,
                "rate":          rate,
                "rows_injected": n_inject,
                "sample_values": out.loc[idx[:3], col].tolist(),
            })

        manifest = {
            "injection_type": "type_errors",
            "details":        details,
            "total_rows_affected": sum(d["rows_injected"] for d in details),
        }
        self._log.append(manifest)
        return out, manifest

    # ─────────────────────────────────────────────
    # 3. OUTLIER / OUT-OF-RANGE INJECTION
    # ─────────────────────────────────────────────

    def inject_outliers(
        self,
        df: pd.DataFrame,
        injections: list[dict],
    ) -> tuple[pd.DataFrame, dict]:
        """
        Inject extreme / impossible values into numeric columns.

        Each injection dict:
            {
                "column": str,
                "value":  float | int,   # the bad value to inject
                "rate":   float,         # fraction of rows
            }

        Examples:
            {"column": "trip_distance", "value": 99999.0, "rate": 0.02}
            {"column": "fare_amount",   "value": -500.0,  "rate": 0.01}
            {"column": "passenger_count", "value": 0,     "rate": 0.03}

        Returns:
            (corrupted_df, manifest)
        """
        out = df.copy()
        details = []

        for spec in injections:
            col   = spec["column"]
            value = spec["value"]
            rate  = spec.get("rate", 0.02)

            if col not in out.columns:
                continue

            n_inject = int(len(out) * rate)
            idx = self.rng.choice(len(out), size=n_inject, replace=False)
            out.loc[idx, col] = value

            details.append({
                "column":        col,
                "injected_value": value,
                "rate":          rate,
                "rows_injected": n_inject,
            })

        manifest = {
            "injection_type": "outliers",
            "details":        details,
            "total_rows_affected": sum(d["rows_injected"] for d in details),
        }
        self._log.append(manifest)
        return out, manifest

    # ─────────────────────────────────────────────
    # 4. SCHEMA DRIFT INJECTION
    # ─────────────────────────────────────────────

    def inject_schema_drift(
        self,
        df: pd.DataFrame,
        rename: dict[str, str] | None = None,
        drop:   list[str]     | None = None,
        add:    dict[str, Any]| None = None,
    ) -> tuple[pd.DataFrame, dict]:
        """
        Simulate schema drift — rename, drop, or add columns.

        Args:
            df:     Clean DataFrame
            rename: {old_name: new_name}  e.g. {"passenger_count": "pax_count"}
            drop:   [col_name]            e.g. ["Airport_fee"]
            add:    {col_name: fill_val}  e.g. {"source_system": "legacy_v1"}

        Returns:
            (corrupted_df, manifest)
        """
        out = df.copy()
        details = {"renamed": {}, "dropped": [], "added": {}}

        if rename:
            valid_renames = {k: v for k, v in rename.items() if k in out.columns}
            out = out.rename(columns=valid_renames)
            details["renamed"] = valid_renames

        if drop:
            valid_drops = [c for c in drop if c in out.columns]
            out = out.drop(columns=valid_drops)
            details["dropped"] = valid_drops

        if add:
            for col, val in add.items():
                out[col] = val
            details["added"] = {k: str(v) for k, v in add.items()}

        manifest = {
            "injection_type": "schema_drift",
            "details":        details,
            "total_rows_affected": len(out),
        }
        self._log.append(manifest)
        return out, manifest

    # ─────────────────────────────────────────────
    # Master — inject_all
    # ─────────────────────────────────────────────

    def inject_all(
        self,
        df: pd.DataFrame,
        config: dict,
        batch_id: str | None = None,
    ) -> tuple[pd.DataFrame, dict]:
        """
        Apply any combination of injections from a config dict.

        Config schema:
        {
            "nulls":        { "col": rate, ... },
            "type_errors":  { "col": error_type, ... },   # optional: "rate" key
            "outliers":     [ {"column": ..., "value": ..., "rate": ...}, ... ],
            "schema_drift": { "rename": {...}, "drop": [...], "add": {...} }
        }

        Returns:
            (corrupted_df, full_manifest)
        """
        batch_id  = batch_id or f"batch_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"
        out       = df.copy()
        manifests = []

        if "nulls" in config and config["nulls"]:
            out, m = self.inject_nulls(out, config["nulls"])
            manifests.append(m)

        if "type_errors" in config and config["type_errors"]:
            rate = config.get("type_error_rate", 0.20)
            out, m = self.inject_type_errors(out, config["type_errors"], rate=rate)
            manifests.append(m)

        if "outliers" in config and config["outliers"]:
            out, m = self.inject_outliers(out, config["outliers"])
            manifests.append(m)

        if "schema_drift" in config and config["schema_drift"]:
            sd = config["schema_drift"]
            out, m = self.inject_schema_drift(
                out,
                rename = sd.get("rename"),
                drop   = sd.get("drop"),
                add    = sd.get("add"),
            )
            manifests.append(m)

        full_manifest = {
            "batch_id":       batch_id,
            "timestamp":      datetime.now(timezone.utc).isoformat(),
            "seed":           self.seed,
            "source_rows":    len(df),
            "output_rows":    len(out),
            "injections":     manifests,
            "injection_types": [m["injection_type"] for m in manifests],
        }

        return out, full_manifest

    # ─────────────────────────────────────────────
    # Utility — reset log
    # ─────────────────────────────────────────────

    def reset(self) -> None:
        """Reset the RNG and injection log (for re-running fresh)."""
        self.rng  = np.random.default_rng(self.seed)
        self._log = []

    def get_log(self) -> list[dict]:
        return self._log.copy()
