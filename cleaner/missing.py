"""Disguised missing-value standardisation and per-column imputation strategies."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from cleaner._utils import count_series_changes, to_nullable_string
from cleaner.config import DEFAULT_MISSING_TOKENS


def _is_text_like_series(series: pd.Series) -> bool:
    """Return True if a Series holds strings/objects rather than numeric, bool, or datetime."""
    if pd.api.types.is_bool_dtype(series):
        return False
    if pd.api.types.is_numeric_dtype(series):
        return False
    if pd.api.types.is_datetime64_any_dtype(series):
        return False
    return bool(pd.api.types.is_string_dtype(series) or series.dtype == object)


def count_disguised_tokens(
    df: pd.DataFrame,
    missing_tokens: list[str] | None = None,
) -> dict[str, dict[str, int]]:
    """Count real NaNs and disguised missing tokens per column without mutating df.

    Args:
        df: Input DataFrame.
        missing_tokens: Case-insensitive tokens treated as missing.

    Returns:
        Mapping of column -> {'real_nan': int, 'disguised': int, 'total': int}.
    """
    tokens = {t.strip().lower() for t in (missing_tokens or DEFAULT_MISSING_TOKENS)}
    tokens.add("")
    counts: dict[str, dict[str, int]] = {}

    for col in df.columns:
        series = df[col]
        real_nan = int(series.isna().sum())
        disguised = 0
        if _is_text_like_series(series) and len(series) > 0:
            norm = to_nullable_string(series).str.strip().str.lower()
            disguised = int((norm.notna() & norm.isin(tokens)).sum())
        counts[str(col)] = {
            "real_nan": real_nan,
            "disguised": disguised,
            "total": real_nan + disguised,
        }
    return counts


def standardise_missing_tokens(
    df: pd.DataFrame,
    missing_tokens: list[str] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Trim whitespace on text columns and replace disguised missing tokens with NA.

    Args:
        df: Working DataFrame (not mutated).
        missing_tokens: List of case-insensitive tokens representing missing values.

    Returns:
        Tuple of (updated DataFrame, stats dict).
    """
    out = df.copy()
    tokens = {t.strip().lower() for t in (missing_tokens or DEFAULT_MISSING_TOKENS)}
    tokens.add("")

    total_cells_changed = 0
    total_tokens_converted = 0
    per_col_converted: dict[str, int] = {}

    for col in out.columns:
        series = out[col]
        if not _is_text_like_series(series):
            continue

        before = to_nullable_string(series)
        trimmed = before.str.strip()
        lowered = trimmed.str.lower()
        is_disguised = lowered.notna() & lowered.isin(tokens)

        converted_count = int(is_disguised.sum())
        cleaned = trimmed.where(~is_disguised, pd.NA)

        out[col] = cleaned
        total_tokens_converted += converted_count
        total_cells_changed += count_series_changes(before, cleaned)
        if converted_count > 0:
            per_col_converted[str(col)] = converted_count

    return out, {
        "cells_changed": total_cells_changed,
        "tokens_converted": total_tokens_converted,
        "per_column_converted": per_col_converted,
    }


def _coerce_fill_constant(raw_val: str, col_type: str | None) -> Any:
    """Convert a string constant from 'fill:<constant>' to the column's target type."""
    if col_type == "currency":
        return float(raw_val)
    if col_type == "integer":
        return int(float(raw_val))
    if col_type == "date":
        return pd.Timestamp(raw_val)
    return raw_val


def apply_missing_strategies(
    df: pd.DataFrame,
    config: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Apply configured missing-value strategies and record '<col>_imputed' boolean flags.

    Args:
        df: Deduplicated, type-normalised DataFrame.
        config: Validated pipeline configuration.

    Returns:
        Tuple of (remaining DataFrame, quarantined missing-row DataFrame, stats dict).
    """
    out = df.copy()
    columns_cfg: dict[str, dict[str, Any]] = config.get("columns", {})

    quarantined_parts: list[pd.DataFrame] = []
    imputed_counts: dict[str, int] = {}
    warnings: list[str] = []
    total_cells_changed = 0

    # First pass: handle 'drop_row' strategies so subsequent medians/modes use retained rows.
    for col, rule in columns_cfg.items():
        if col not in out.columns:
            continue
        if rule.get("missing_strategy", "keep") != "drop_row":
            continue
        missing_mask = out[col].isna()
        if missing_mask.any():
            rejected = out.loc[missing_mask].copy()
            rejected["reject_reason"] = f"missing_{col}"
            quarantined_parts.append(rejected)
            out = out.loc[~missing_mask].copy()

    # Second pass: handle imputation strategies and add '<col>_imputed' flags.
    for col, rule in columns_cfg.items():
        if col not in out.columns:
            continue
        strategy = rule.get("missing_strategy", "keep")
        col_type = rule.get("type")
        if strategy in {"keep", "drop_row"}:
            continue

        flag_col = f"{col}_imputed"
        if flag_col in out.columns:
            existing_flag = out[flag_col].fillna(False).astype(bool)
        else:
            existing_flag = pd.Series(False, index=out.index, dtype=bool)

        was_na = out[col].isna()
        newly_imputed = pd.Series(False, index=out.index, dtype=bool)

        if len(out) == 0:
            out[flag_col] = existing_flag
            imputed_counts[col] = 0
            continue

        if strategy.startswith("fill:"):
            fill_val = _coerce_fill_constant(strategy[len("fill:") :], col_type)
            if was_na.any():
                out[col] = out[col].fillna(fill_val)
                newly_imputed = was_na & out[col].notna()

        elif strategy == "fill_median":
            valid_vals = out[col].dropna()
            if valid_vals.empty:
                warnings.append(
                    f"Skipped 'fill_median' for '{col}': column has no valid values."
                )
            else:
                median_val = float(valid_vals.median())
                if col_type == "integer":
                    median_val = int(round(median_val))
                if was_na.any():
                    out[col] = out[col].fillna(median_val)
                    newly_imputed = was_na & out[col].notna()

        elif strategy.startswith("fill_median_by:"):
            group_col = strategy[len("fill_median_by:") :].strip()
            valid_vals = out[col].dropna()
            if valid_vals.empty:
                warnings.append(
                    f"Skipped '{strategy}' for '{col}': column has no valid values."
                )
            else:
                # Compute group medians using pandas groupby + transform.
                group_medians = out.groupby(group_col, dropna=False)[col].transform("median")
                overall_median = float(valid_vals.median())
                fill_series = group_medians.fillna(overall_median)
                if col_type == "integer":
                    fill_series = fill_series.round().astype("Int64")
                if was_na.any():
                    out[col] = out[col].fillna(fill_series)
                    newly_imputed = was_na & out[col].notna()

        elif strategy == "fill_mode":
            modes = out[col].dropna().mode()
            if modes.empty:
                warnings.append(
                    f"Skipped 'fill_mode' for '{col}': column has no valid values."
                )
            else:
                mode_val = modes.iloc[0]
                if was_na.any():
                    out[col] = out[col].fillna(mode_val)
                    newly_imputed = was_na & out[col].notna()

        filled_count = int(newly_imputed.sum())
        total_cells_changed += filled_count
        imputed_counts[col] = filled_count
        out[flag_col] = (existing_flag | newly_imputed).astype(bool)

    if quarantined_parts:
        quarantined_df = pd.concat(quarantined_parts, ignore_index=True)
    else:
        quarantined_df = pd.DataFrame(columns=list(out.columns) + ["reject_reason"])

    return out, quarantined_df, {
        "cells_changed": total_cells_changed,
        "rows_quarantined": len(quarantined_df),
        "imputed_counts": imputed_counts,
        "warnings": warnings,
    }
