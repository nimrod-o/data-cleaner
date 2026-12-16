"""IQR-based outlier flagging (flag only, never deletes rows)."""

from __future__ import annotations

from typing import Any

import pandas as pd


def flag_outliers_iqr(
    df: pd.DataFrame,
    columns: list[str] | None = None,
    iqr_multiplier: float = 1.5,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Flag numeric outliers using the Interquartile Range (IQR) rule.

    Adds a boolean '<column>_outlier' column for each configured column.
    Rows outside [Q1 - k * IQR, Q3 + k * IQR] are flagged True; rows are never deleted.

    Args:
        df: Working DataFrame after missing-value handling.
        columns: Numeric column names to evaluate.
        iqr_multiplier: Fence multiplier k (standard Tukey fence is 1.5).

    Returns:
        Tuple of (DataFrame with '<col>_outlier' flags, stats dict).
    """
    out = df.copy()
    outlier_counts: dict[str, int] = {}
    bounds: dict[str, dict[str, float]] = {}
    warnings: list[str] = []

    for col in columns or []:
        if col not in out.columns:
            continue
        flag_col = f"{col}_outlier"
        numeric_col = pd.to_numeric(out[col], errors="coerce")
        valid = numeric_col.dropna()

        if len(valid) < 4:
            out[flag_col] = pd.Series(False, index=out.index, dtype=bool)
            outlier_counts[col] = 0
            if len(valid) == 0 and len(out) > 0:
                warnings.append(
                    f"Skipped IQR outlier calculation for '{col}': no valid numeric values."
                )
            continue

        q1 = float(valid.quantile(0.25))
        q3 = float(valid.quantile(0.75))
        iqr = q3 - q1
        lower = q1 - iqr_multiplier * iqr
        upper = q3 + iqr_multiplier * iqr

        is_outlier = numeric_col.notna() & ((numeric_col < lower) | (numeric_col > upper))
        out[flag_col] = is_outlier.astype(bool)
        outlier_counts[col] = int(is_outlier.sum())
        bounds[col] = {"q1": q1, "q3": q3, "iqr": iqr, "lower": lower, "upper": upper}

    return out, {
        "outlier_counts": outlier_counts,
        "bounds": bounds,
        "warnings": warnings,
    }
