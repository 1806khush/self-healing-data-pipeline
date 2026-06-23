"""
src/simulation/batch_simulator.py

Configurable batch simulator for the Self-Healing Data Pipeline — Day 15.

Wraps fault injection into a reusable interface that Week 3 agent tests can
drive without duplicating injection logic across notebooks and test files.

Usage
-----
    from src.simulation.batch_simulator import BatchSimulator

    sim = BatchSimulator(base_df, profile, rng_seed=15)

    # Named preset
    df = sim.generate_batch("cascade")

    # Fully custom
    df = sim.generate_batch({
        "null_columns":   {"fare_amount": 0.10, "tip_amount": 0.05},
        "type_errors":    {"trip_distance": 0.08},
        "schema_renames": {"fare_amount": "fare_amt"},
        "outliers":       {"total_amount": 0.03},
    })

    # Run a named scenario end-to-end and get a pipeline report
    healed_df, report = sim.run_scenario("multi_fault", pipeline_fn, profile=profile)

Fault config schema
-------------------
{
    "null_columns":   {col: fraction, ...},   # inject NaN
    "type_errors":    {col: fraction, ...},   # replace with "UNKNOWN" (string)
    "schema_renames": {col: new_name, ...},   # rename columns
    "outliers":       {col: fraction, ...},   # inject extreme values (10× max)
    "batch_size":     int,                    # rows to sample (default 500)
}

All fractions are in [0, 1].  Missing keys default to no fault of that type.
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
import pandas as pd

# ──────────────────────────────────────────────────────────────────────────────
# Named fault profiles
# ──────────────────────────────────────────────────────────────────────────────

FAULT_PROFILES: dict[str, dict] = {
    "clean": {},

    "nulls_light": {
        "null_columns": {"fare_amount": 0.05},
    },
    "nulls_heavy": {
        "null_columns": {"fare_amount": 0.15, "trip_distance": 0.10},
    },
    "nulls_multi": {
        "null_columns": {
            "fare_amount":    0.10,
            "trip_distance":  0.08,
            "tip_amount":     0.06,
        },
    },

    "type_errors": {
        "type_errors": {"trip_distance": 0.08},
    },
    "type_errors_heavy": {
        "type_errors": {"trip_distance": 0.15, "passenger_count": 0.10},
    },

    "schema_drift": {
        "schema_renames": {"fare_amount": "fare_amt"},
    },

    "outliers_light": {
        "outliers": {"total_amount": 0.03},
    },

    "cascade": {
        "schema_renames": {"fare_amount": "fare_amt"},
        "null_columns":   {"fare_amount": 0.10},
    },

    "multi_fault": {
        "null_columns":   {"fare_amount": 0.10},
        "type_errors":    {"trip_distance": 0.06},
        "schema_renames": {"fare_amount": "fare_amt"},
    },

    "worst_case": {
        "null_columns":   {"fare_amount": 0.20, "trip_distance": 0.10},
        "type_errors":    {"trip_distance": 0.10, "passenger_count": 0.08},
        "schema_renames": {"fare_amount": "fare_amt"},
        "outliers":       {"total_amount": 0.05},
    },
}


# ──────────────────────────────────────────────────────────────────────────────
# BatchSimulator
# ──────────────────────────────────────────────────────────────────────────────

class BatchSimulator:
    """
    Generates fault-injected DataFrames from a clean baseline.

    Parameters
    ----------
    base_df   : Clean baseline DataFrame (all numeric, no nulls)
    profile   : Pipeline baseline profile dict
    rng_seed  : Seed for reproducibility (default 15)
    """

    DEFAULT_BATCH_SIZE = 500

    def __init__(
        self,
        base_df: pd.DataFrame,
        profile: dict,
        rng_seed: int = 15,
    ) -> None:
        self.base_df = base_df.copy()
        self.profile = profile
        self._rng = np.random.default_rng(rng_seed)

    # ── Public API ────────────────────────────────────────────────────────────

    def generate_batch(
        self,
        fault_config: dict | str | None = None,
        batch_id: str | None = None,
    ) -> pd.DataFrame:
        """
        Return a fault-injected copy of the baseline.

        Parameters
        ----------
        fault_config : dict of fault specs, a named profile string from
                       FAULT_PROFILES, or None (returns a clean batch).
        batch_id     : Optional label (ignored; available for callers to tag logs)
        """
        if fault_config is None:
            cfg = {}
        elif isinstance(fault_config, str):
            if fault_config not in FAULT_PROFILES:
                raise ValueError(
                    f"Unknown fault profile '{fault_config}'. "
                    f"Available: {sorted(FAULT_PROFILES)}"
                )
            cfg = FAULT_PROFILES[fault_config]
        else:
            cfg = fault_config

        batch_size = int(cfg.get("batch_size", self.DEFAULT_BATCH_SIZE))

        # Sample from baseline
        idx = self._rng.choice(len(self.base_df), batch_size, replace=False)
        out = self.base_df.iloc[idx].reset_index(drop=True).copy()

        # Apply faults in a fixed order so cascades are predictable
        out = self._inject_nulls(out, cfg.get("null_columns", {}))
        out = self._inject_type_errors(out, cfg.get("type_errors", {}))
        out = self._inject_outliers(out, cfg.get("outliers", {}))
        out = self._inject_schema_renames(out, cfg.get("schema_renames", {}))

        return out

    def run_scenario(
        self,
        fault_config: dict | str | None,
        pipeline_fn: Callable,
        batch_id: str | None = None,
        **pipeline_kwargs,
    ) -> tuple[pd.DataFrame, dict]:
        """
        Generate a batch and immediately run it through pipeline_fn.

        Parameters
        ----------
        fault_config    : fault dict or named profile string
        pipeline_fn     : callable with signature (df, profile=..., batch_id=..., **kw)
                          → (healed_df, report)
        batch_id        : label passed to pipeline_fn
        pipeline_kwargs : forwarded verbatim to pipeline_fn

        Returns
        -------
        (healed_df, pipeline_report)
        """
        df = self.generate_batch(fault_config, batch_id=batch_id)
        return pipeline_fn(
            df,
            profile=self.profile,
            batch_id=batch_id,
            **pipeline_kwargs,
        )

    # ── Fault injection helpers ───────────────────────────────────────────────

    def _inject_nulls(self, df: pd.DataFrame, spec: dict[str, float]) -> pd.DataFrame:
        """Replace `fraction` of rows in each specified column with NaN."""
        for col, fraction in spec.items():
            if col not in df.columns:
                continue
            n = max(1, int(fraction * len(df)))
            rows = self._rng.choice(len(df), n, replace=False)
            df.loc[rows, col] = np.nan
        return df

    def _inject_type_errors(self, df: pd.DataFrame, spec: dict[str, float]) -> pd.DataFrame:
        """Replace `fraction` of rows in each column with the string 'UNKNOWN'."""
        for col, fraction in spec.items():
            if col not in df.columns:
                continue
            n = max(1, int(fraction * len(df)))
            rows = self._rng.choice(len(df), n, replace=False)
            # Widen to object before string assignment (pandas 2.x requirement)
            df[col] = df[col].astype(object)
            df.loc[rows, col] = "UNKNOWN"
        return df

    def _inject_outliers(self, df: pd.DataFrame, spec: dict[str, float]) -> pd.DataFrame:
        """Replace `fraction` of rows in each column with an extreme value (10× column max)."""
        for col, fraction in spec.items():
            if col not in df.columns:
                continue
            n = max(1, int(fraction * len(df)))
            rows = self._rng.choice(len(df), n, replace=False)
            col_max = pd.to_numeric(df[col], errors="coerce").max()
            extreme = col_max * 10 if not np.isnan(col_max) else 9999.0
            df.loc[rows, col] = extreme
        return df

    def _inject_schema_renames(self, df: pd.DataFrame, spec: dict[str, str]) -> pd.DataFrame:
        """Rename columns per the spec dict {old_name: new_name}."""
        rename_map = {k: v for k, v in spec.items() if k in df.columns}
        return df.rename(columns=rename_map)

    # ── Convenience ──────────────────────────────────────────────────────────

    @staticmethod
    def list_profiles() -> list[str]:
        """Return sorted list of named fault profile keys."""
        return sorted(FAULT_PROFILES)

    def fault_summary(self, fault_config: dict | str | None) -> str:
        """Return a one-line human-readable description of a fault config."""
        if fault_config is None:
            return "clean"
        if isinstance(fault_config, str):
            return fault_config
        parts = []
        for col, frac in fault_config.get("null_columns", {}).items():
            parts.append(f"null:{col}={frac:.0%}")
        for col, frac in fault_config.get("type_errors", {}).items():
            parts.append(f"type:{col}={frac:.0%}")
        for old, new in fault_config.get("schema_renames", {}).items():
            parts.append(f"rename:{old}→{new}")
        for col, frac in fault_config.get("outliers", {}).items():
            parts.append(f"outlier:{col}={frac:.0%}")
        return ", ".join(parts) if parts else "clean"
