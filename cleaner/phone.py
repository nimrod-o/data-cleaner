"""Kenyan mobile phone number normalisation (phone_ke)."""

from __future__ import annotations

import re

import pandas as pd

from cleaner._utils import count_series_changes, to_nullable_string

# Matches formatting separators (spaces, hyphens, parentheses) inside phone numbers.
# Matches: " ", "-", "(", ")" in "0712-345 678" or "(+254) 712 345 678".
# Rejects: digits, '+', and letters.
_PHONE_SEPARATORS_RE = re.compile(r"[\s\-()]+")

# Matches valid Kenyan mobile numbers after separator removal, capturing the 9-digit subscriber part.
# Matches: "+254712345678", "254712345678", "0712345678", "712345678", "0112345678", "112345678".
# Rejects: "07123456789" (too long), "0712" (too short), "0202345678" (Nairobi landline), "0712abc678".
_KE_MOBILE_RE = re.compile(r"^(?:\+?254|0)?([71]\d{8})$")


def _normalise_single_phone(raw_value: object) -> object:
    """Normalise a single Kenyan mobile number string to +254XXXXXXXXX or return pd.NA."""
    if pd.isna(raw_value):
        return pd.NA
    text = str(raw_value).strip()
    if not text:
        return pd.NA
    compact = _PHONE_SEPARATORS_RE.sub("", text)
    match = _KE_MOBILE_RE.match(compact)
    if match is None:
        return pd.NA
    return f"+254{match.group(1)}"


def clean_phone_ke(series: pd.Series) -> tuple[pd.Series, dict[str, int]]:
    """Normalise Kenyan mobile numbers to E.164 format (+2547XXXXXXXX / +2541XXXXXXXX).

    Args:
        series: Raw phone number Series.

    Returns:
        Tuple of (cleaned string Series, counts dict with 'changed' and 'invalid').
    """
    before = to_nullable_string(series)

    # .apply is used here because phone normalisation combines separator stripping,
    # prefix/length regex matching, capture-group extraction, and '+254' reformatting
    # per value with explicit invalid-to-NA handling.
    normalised = before.apply(_normalise_single_phone)
    cleaned = to_nullable_string(normalised)

    invalid_count = int((before.notna() & cleaned.isna()).sum())
    return cleaned, {
        "changed": count_series_changes(before, cleaned),
        "invalid": invalid_count,
    }
