"""Text, identifier, email, and fuzzy category column cleaners."""

from __future__ import annotations

import difflib
import re
from typing import Iterable

import pandas as pd

from cleaner._utils import count_series_changes, to_nullable_string

# Matches one or more whitespace characters so inner spacing collapses to a single space.
# Matches: "John   Kamau", "Mary\tWanjiku" -> "John Kamau", "Mary Wanjiku".
# Rejects: single non-whitespace characters.
_INNER_WHITESPACE_RE = re.compile(r"\s+")

# Matches non-alphanumeric runs when converting messy headers to snake_case.
# Matches: " (KES)", " ", "-", "/" in "Amount (KES)" -> "amount_kes".
# Rejects: ASCII letters and digits [a-z0-9].
_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")

# Matches valid lowercased email addresses with a local part, '@', domain, and 2+ letter TLD.
# Matches: "john.kamau@gmail.com", "info@biashara-ke.co.ke".
# Rejects: "john.gmail.com" (missing '@'), "mary@gmail,com" (comma typo), "user@domain" (no TLD).
_EMAIL_RE = re.compile(r"^[a-z0-9._%+\-]+@[a-z0-9.\-]+\.[a-z]{2,}$")


def standardise_column_name(name: str) -> str:
    """Convert a single raw column header into clean snake_case.

    Args:
        name: Raw header string (e.g. "Amount (KES)" or "Customer Name ").

    Returns:
        Normalised snake_case header (e.g. "amount_kes", "customer_name").
    """
    cleaned = str(name).strip().lower()
    cleaned = _NON_ALNUM_RE.sub("_", cleaned)
    return cleaned.strip("_")


def standardise_column_names(columns: Iterable[str]) -> list[str]:
    """Convert an iterable of raw column headers into snake_case names."""
    return [standardise_column_name(col) for col in columns]


def _build_prefix_regex(prefixes: list[str]) -> re.Pattern[str] | None:
    """Compile a case-insensitive leading-title regex from configured prefixes."""
    cleaned = [p.strip().rstrip(".") for p in prefixes if p.strip()]
    if not cleaned:
        return None
    # Sort longest-first so e.g. "Mrs" is tried before "Mr".
    cleaned.sort(key=len, reverse=True)
    alternation = "|".join(re.escape(p) for p in cleaned)
    return re.compile(rf"^(?:{alternation})\.?\s+", flags=re.IGNORECASE)


def clean_id(series: pd.Series) -> tuple[pd.Series, dict[str, int]]:
    """Standardise ID strings by trimming whitespace and upper-casing.

    Args:
        series: Raw identifier Series.

    Returns:
        Tuple of (cleaned string Series, counts dict with 'changed' and 'invalid').
    """
    before = to_nullable_string(series)
    cleaned = before.str.strip().str.upper()
    cleaned = cleaned.where(cleaned != "", pd.NA)
    return cleaned, {"changed": count_series_changes(before, cleaned), "invalid": 0}


def clean_text(
    series: pd.Series,
    case: str | None = "title",
    strip_prefixes: list[str] | None = None,
) -> tuple[pd.Series, dict[str, int]]:
    """Normalise free-text fields: trim, collapse inner spaces, optional prefix removal & casing.

    Args:
        series: Raw text Series.
        case: Target casing ('title', 'lower', 'upper', or 'none'/None).
        strip_prefixes: Optional list of leading title prefixes (e.g. ['Mr.', 'Mrs.']).

    Returns:
        Tuple of (cleaned string Series, counts dict with 'changed' and 'invalid').
    """
    before = to_nullable_string(series)
    cleaned = before.str.strip()
    cleaned = cleaned.str.replace(_INNER_WHITESPACE_RE, " ", regex=True)

    if strip_prefixes:
        prefix_re = _build_prefix_regex(strip_prefixes)
        if prefix_re is not None:
            cleaned = cleaned.str.replace(prefix_re, "", regex=True).str.strip()

    cleaned = cleaned.where(cleaned != "", pd.NA)

    if case == "title":
        cleaned = cleaned.str.title()
    elif case == "lower":
        cleaned = cleaned.str.lower()
    elif case == "upper":
        cleaned = cleaned.str.upper()

    return cleaned, {"changed": count_series_changes(before, cleaned), "invalid": 0}


def clean_email(series: pd.Series) -> tuple[pd.Series, dict[str, int]]:
    """Normalise email addresses and coerce invalid formats to missing.

    Args:
        series: Raw email Series.

    Returns:
        Tuple of (cleaned string Series, counts dict with 'changed' and 'invalid').
    """
    before = to_nullable_string(series)
    normalised = before.str.strip().str.lower()
    normalised = normalised.where(normalised != "", pd.NA)

    valid_mask = normalised.str.match(_EMAIL_RE, na=False)
    was_present = normalised.notna()
    invalid_count = int((was_present & ~valid_mask).sum())

    cleaned = normalised.where(valid_mask, pd.NA)
    return cleaned, {
        "changed": count_series_changes(before, cleaned),
        "invalid": invalid_count,
    }


def clean_category(
    series: pd.Series,
    canonical: list[str],
    aliases: dict[str, str] | None = None,
    cutoff: float = 0.75,
) -> tuple[pd.Series, dict[str, int]]:
    """Map messy categorical strings to a canonical vocabulary via aliases and fuzzy matching.

    Exact and alias matches are applied vectorised via Series.map; only remaining
    unmatched non-null strings fall back to difflib.get_close_matches via .apply.

    Args:
        series: Raw category Series.
        canonical: Allowed canonical category labels.
        aliases: Optional mapping from known messy variants to canonical labels.
        cutoff: Similarity threshold in (0, 1] for difflib.get_close_matches.

    Returns:
        Tuple of (cleaned string Series, counts dict with 'changed' and 'invalid').
    """
    before = to_nullable_string(series)
    normalised_key = (
        before.str.strip()
        .str.replace(_INNER_WHITESPACE_RE, " ", regex=True)
        .str.lower()
    )

    canonical_by_lower: dict[str, str] = {c.strip().lower(): c for c in canonical}
    exact_lookup: dict[str, str] = dict(canonical_by_lower)
    if aliases:
        for alias_key, target in aliases.items():
            norm_alias = _INNER_WHITESPACE_RE.sub(" ", str(alias_key).strip().lower())
            exact_lookup[norm_alias] = target

    # Step A: vectorised exact + alias mapping handles the bulk of values without Python loops.
    mapped = normalised_key.map(exact_lookup)

    # Step B: only unmatched non-null values need fuzzy sequence matching.
    unmatched_mask = normalised_key.notna() & mapped.isna()
    if unmatched_mask.any():
        canonical_keys = list(canonical_by_lower.keys())

        def _fuzzy_lookup(val: str) -> str | object:
            matches = difflib.get_close_matches(val, canonical_keys, n=1, cutoff=cutoff)
            if matches:
                return canonical_by_lower[matches[0]]
            return pd.NA

        # .apply is required here because difflib.get_close_matches computes per-string
        # SequenceMatcher ratios against the canonical vocabulary, which has no
        # vectorised pandas equivalent.
        fuzzy_results = normalised_key.loc[unmatched_mask].apply(_fuzzy_lookup)
        mapped = mapped.astype(object)
        mapped.loc[unmatched_mask] = fuzzy_results

    cleaned = to_nullable_string(mapped)
    invalid_count = int((before.notna() & cleaned.isna()).sum())
    return cleaned, {
        "changed": count_series_changes(before, cleaned),
        "invalid": invalid_count,
    }
