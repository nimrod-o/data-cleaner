"""Exact and near-duplicate detection with most-complete record selection."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def deduplicate(
    df: pd.DataFrame,
    subset: list[str] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Remove exact duplicates, then near-duplicates keeping the most complete record.

    Completeness is measured as the count of non-null fields across the row.
    Ties preserve the earlier record in original row order. Rows with missing
    values in any key of `subset` are excluded from near-duplicate matching so
    unrelated incomplete rows are never collapsed together.

    Args:
        df: Normalised, validated DataFrame.
        subset: Column names defining a near-duplicate record key.

    Returns:
        Tuple of (deduplicated DataFrame, stats dict).
    """
    if len(df) == 0:
        return df.copy(), {
            "exact_duplicates_removed": 0,
            "near_duplicates_removed": 0,
            "duplicates_removed": 0,
        }

    # 1. Exact duplicates across all columns.
    exact_mask = df.duplicated(keep="first")
    exact_removed = int(exact_mask.sum())
    after_exact = df.loc[~exact_mask].copy()

    near_removed = 0
    valid_subset = [col for col in (subset or []) if col in after_exact.columns]
    if valid_subset and len(after_exact) > 1:
        work = after_exact.copy()
        work["_completeness_score"] = work.notna().sum(axis=1)
        work["_orig_pos"] = np.arange(len(work))

        # Sort so the most complete copy comes first (tie-break: earliest original row).
        work = work.sort_values(
            by=["_completeness_score", "_orig_pos"],
            ascending=[False, True],
            kind="mergesort",
        )

        # Only rows with complete keys in `valid_subset` participate in near-dup matching.
        key_complete = work[valid_subset].notna().all(axis=1)
        dup_on_subset = work.duplicated(subset=valid_subset, keep="first")
        near_mask = key_complete & dup_on_subset
        near_removed = int(near_mask.sum())

        kept = work.loc[~near_mask].sort_values(by="_orig_pos", ascending=True)
        after_exact = kept.drop(columns=["_completeness_score", "_orig_pos"]).reset_index(
            drop=True
        )
    else:
        after_exact = after_exact.reset_index(drop=True)

    return after_exact, {
        "exact_duplicates_removed": exact_removed,
        "near_duplicates_removed": near_removed,
        "duplicates_removed": exact_removed + near_removed,
    }
