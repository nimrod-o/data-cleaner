"""Mixed-format date parsing and bound checking."""

from __future__ import annotations

import pandas as pd

from cleaner._utils import count_series_changes, to_nullable_string


def resolve_date_bound(bound: str | None) -> pd.Timestamp | None:
    """Resolve an ISO date string or 'today' into a normalised pandas Timestamp."""
    if bound is None:
        return None
    text = str(bound).strip()
    if not text:
        return None
    if text.lower() == "today":
        return pd.Timestamp.today().normalize()
    return pd.Timestamp(text).normalize()


def clean_date(
    series: pd.Series,
    dayfirst: bool = True,
    min_date: str | None = None,
    max_date: str | None = None,
) -> tuple[pd.Series, dict[str, int]]:
    """Parse mixed-format dates with day-first default and optional min/max bounds.

    Args:
        series: Raw date Series.
        dayfirst: Interpret ambiguous numeric dates like 04/05/2025 as DD/MM/YYYY.
        min_date: Optional inclusive minimum ISO date bound (or 'today').
        max_date: Optional inclusive maximum ISO date bound (or 'today').

    Returns:
        Tuple of (datetime64 Series, counts dict with 'changed', 'invalid', 'out_of_bounds').
    """
    if pd.api.types.is_datetime64_any_dtype(series):
        parsed = pd.to_datetime(series, errors="coerce")
        before_was_present = series.notna()
        parse_invalid = 0
    else:
        before_str = to_nullable_string(series).str.strip()
        before_str = before_str.where(before_str != "", pd.NA)
        before_was_present = before_str.notna()

        # Parse unambiguous ISO YYYY-MM-DD first so dayfirst=True never swaps month/day
        # on ISO dates (dateutil/pandas mixed parser can misinterpret YYYY-MM-DD when dayfirst=True).
        iso_parsed = pd.to_datetime(before_str, format="%Y-%m-%d", errors="coerce")
        remaining = before_str.where(iso_parsed.isna(), pd.NA)
        mixed_parsed = pd.to_datetime(
            remaining, format="mixed", dayfirst=dayfirst, errors="coerce"
        )
        parsed = iso_parsed.fillna(mixed_parsed)
        parse_invalid = int((before_was_present & parsed.isna()).sum())

    out_of_bounds = 0
    min_ts = resolve_date_bound(min_date)
    max_ts = resolve_date_bound(max_date)

    if min_ts is not None:
        below_min = parsed.notna() & (parsed < min_ts)
        out_of_bounds += int(below_min.sum())
        parsed = parsed.where(~below_min, pd.NaT)

    if max_ts is not None:
        above_max = parsed.notna() & (parsed > max_ts)
        out_of_bounds += int(above_max.sum())
        parsed = parsed.where(~above_max, pd.NaT)

    # Normalise already-datetime vs freshly-parsed comparison for idempotency.
    if pd.api.types.is_datetime64_any_dtype(series):
        changed = int((series.notna() & parsed.isna()).sum())
    else:
        changed = count_series_changes(series, parsed)

    return parsed, {
        "changed": changed,
        "invalid": parse_invalid,
        "out_of_bounds": out_of_bounds,
    }
