"""Internal helper utilities shared across column cleaners."""

from __future__ import annotations

import pandas as pd


def to_nullable_string(series: pd.Series) -> pd.Series:
    """Convert a Series to pandas nullable StringDtype without turning NaN into 'nan'."""
    if pd.api.types.is_string_dtype(series):
        return series.astype("string")
    # Convert non-null non-string scalars (e.g. ints/floats passed in tests) cleanly,
    # while keeping missing values as <NA>.
    s_obj = series.astype(object)
    mapped = s_obj.where(s_obj.isna(), s_obj.astype(str))
    return mapped.astype("string")


def count_series_changes(before: pd.Series, after: pd.Series) -> int:
    """Count how many cells changed value or nullness between two aligned Series."""
    if len(before) == 0:
        return 0
    b_na = before.isna()
    a_na = after.isna()
    nullness_changed = b_na ^ a_na
    both_valid = (~b_na) & (~a_na)
    value_changed = pd.Series(False, index=before.index)
    if both_valid.any():
        value_changed.loc[both_valid] = (
            before.loc[both_valid].astype(str) != after.loc[both_valid].astype(str)
        )
    return int((nullness_changed | value_changed).sum())
