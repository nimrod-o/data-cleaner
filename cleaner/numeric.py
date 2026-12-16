"""Currency, integer, and number-word column cleaners."""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from cleaner._utils import count_series_changes, to_nullable_string

# Matches Kenyan currency labels anywhere in the amount string.
# Matches: "KES", "Ksh", "Ksh.", "Kshs" in "KES 1,500" or "Ksh1500".
# Rejects: standalone "k" suffix in "1.5k".
_CURRENCY_LABEL_RE = re.compile(r"(?:kes|kshs?)\.?", flags=re.IGNORECASE)

# Matches thousands commas, "/=" suffix, and whitespace in currency strings.
# Matches: ",", "/=", " " in "1,500.00" or "1500/=".
# Rejects: digits, ".", "+", "-", and "k".
_CURRENCY_NOISE_RE = re.compile(r"(?:,|/=|\s+)")

# Matches shorthand thousands notation such as "1.5k" or "2K" and captures the number.
# Matches: "1.5k", "2K", "-3.2k".
# Rejects: "1500", "1.5m", "k".
_K_SUFFIX_RE = re.compile(r"^([+-]?\d+(?:\.\d+)?)k$", flags=re.IGNORECASE)


def _build_number_words_map() -> dict[str, str]:
    """Build a 0..99 English number-word to digit-string lookup dictionary."""
    ones = [
        "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
        "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
        "seventeen", "eighteen", "nineteen",
    ]
    tens = {
        20: "twenty",
        30: "thirty",
        40: "forty",
        50: "fifty",
        60: "sixty",
        70: "seventy",
        80: "eighty",
        90: "ninety",
    }
    mapping: dict[str, str] = {word: str(idx) for idx, word in enumerate(ones)}
    for tens_val, tens_word in tens.items():
        mapping[tens_word] = str(tens_val)
        for ones_val in range(1, 10):
            ones_word = ones[ones_val]
            mapping[f"{tens_word}-{ones_word}"] = str(tens_val + ones_val)
            mapping[f"{tens_word} {ones_word}"] = str(tens_val + ones_val)
    return mapping


_NUMBER_WORDS_MAP: dict[str, str] = _build_number_words_map()


def clean_currency(series: pd.Series) -> tuple[pd.Series, dict[str, int]]:
    """Parse messy Kenyan currency strings into float64 amounts.

    Handles 'KES', 'Ksh', commas, '/=', spaces, and '1.5k'-style suffixes.
    Unparseable non-null strings become NaN and are counted as invalid.

    Args:
        series: Raw currency Series.

    Returns:
        Tuple of (float64 Series, counts dict with 'changed' and 'invalid').
    """
    if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
        cleaned = series.astype("float64")
        return cleaned, {"changed": 0, "invalid": 0}

    before_str = to_nullable_string(series)
    stripped = (
        before_str.str.strip()
        .str.replace(_CURRENCY_LABEL_RE, "", regex=True)
        .str.replace(_CURRENCY_NOISE_RE, "", regex=True)
    )
    stripped = stripped.where(stripped != "", pd.NA)

    has_k = stripped.str.match(_K_SUFFIX_RE, na=False)
    k_extracted = stripped.str.extract(_K_SUFFIX_RE)[0]
    k_values = pd.to_numeric(k_extracted, errors="coerce") * 1000.0
    plain_values = pd.to_numeric(stripped.where(~has_k, pd.NA), errors="coerce")

    numeric = pd.Series(
        np.where(has_k, k_values, plain_values),
        index=series.index,
        dtype="float64",
    )
    invalid_count = int((before_str.notna() & numeric.isna()).sum())
    return numeric, {
        "changed": count_series_changes(series, numeric),
        "invalid": invalid_count,
    }


def _build_unit_suffix_regex(units: list[str]) -> re.Pattern[str] | None:
    """Compile a regex stripping configured trailing units such as 'yrs' or 'years'."""
    cleaned = [u.strip() for u in units if u.strip()]
    if not cleaned:
        return None
    cleaned.sort(key=len, reverse=True)
    alternation = "|".join(re.escape(u) for u in cleaned)
    return re.compile(rf"\s*(?:{alternation})\.?$", flags=re.IGNORECASE)


def clean_integer(
    series: pd.Series,
    strip_units: list[str] | None = None,
) -> tuple[pd.Series, dict[str, int]]:
    """Parse messy integers, float-strings ('2.0'), number words, and optional unit suffixes.

    Args:
        series: Raw integer Series.
        strip_units: Optional trailing unit words to strip (e.g. ['yrs', 'years']).

    Returns:
        Tuple of (nullable Int64 Series, counts dict with 'changed' and 'invalid').
    """
    if pd.api.types.is_integer_dtype(series) and not pd.api.types.is_bool_dtype(series):
        cleaned = series.astype("Int64")
        return cleaned, {"changed": 0, "invalid": 0}

    if pd.api.types.is_float_dtype(series):
        whole_mask = series.notna() & (series % 1 == 0)
        invalid_count = int((series.notna() & ~whole_mask).sum())
        cleaned = series.where(whole_mask, np.nan).astype("Int64")
        return cleaned, {
            "changed": count_series_changes(series, cleaned),
            "invalid": invalid_count,
        }

    before_str = to_nullable_string(series)
    norm = before_str.str.strip().str.lower()

    if strip_units:
        unit_re = _build_unit_suffix_regex(strip_units)
        if unit_re is not None:
            norm = norm.str.replace(unit_re, "", regex=True).str.strip()

    norm = norm.where(norm != "", pd.NA)

    # Vectorised replacement of exact English number words ("two", "twenty-five").
    word_hits = norm.isin(_NUMBER_WORDS_MAP)
    norm_with_words = norm.where(~word_hits, norm.map(_NUMBER_WORDS_MAP))

    parsed = pd.to_numeric(norm_with_words, errors="coerce")
    whole_mask = parsed.notna() & np.isfinite(parsed) & (parsed % 1 == 0)
    cleaned = parsed.where(whole_mask, np.nan).astype("Int64")

    invalid_count = int((before_str.notna() & cleaned.isna()).sum())
    return cleaned, {
        "changed": count_series_changes(series, cleaned),
        "invalid": invalid_count,
    }
