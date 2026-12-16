"""Core cleaning pipeline orchestration (clean_dataset and CleaningResult)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from cleaner.config import DEFAULT_MISSING_TOKENS, validate_config
from cleaner.dates import clean_date, resolve_date_bound
from cleaner.duplicates import deduplicate
from cleaner.missing import (
    apply_missing_strategies,
    count_disguised_tokens,
    standardise_missing_tokens,
)
from cleaner.numeric import clean_currency, clean_integer
from cleaner.outliers import flag_outliers_iqr
from cleaner.phone import clean_phone_ke
from cleaner.report import make_step_entry
from cleaner.text import (
    clean_category,
    clean_email,
    clean_id,
    clean_text,
    standardise_column_names,
)


@dataclass
class CleaningResult:
    """Container returned by clean_dataset() holding clean data, quarantine, and audit log."""

    clean_df: pd.DataFrame
    quarantine_df: pd.DataFrame
    report: dict[str, Any]


def _apply_column_cleaner(
    series: pd.Series,
    rule: dict[str, Any],
    validation_rule: dict[str, Any],
) -> tuple[pd.Series, dict[str, int]]:
    """Dispatch a single column to its configured type-specific cleaner."""
    col_type = rule["type"]
    if col_type == "id":
        return clean_id(series)
    if col_type == "text":
        return clean_text(
            series,
            case=rule.get("case", "title"),
            strip_prefixes=rule.get("strip_prefixes"),
        )
    if col_type == "phone_ke":
        return clean_phone_ke(series)
    if col_type == "email":
        return clean_email(series)
    if col_type == "category":
        return clean_category(
            series,
            canonical=rule["canonical"],
            aliases=rule.get("aliases"),
            cutoff=float(rule.get("cutoff", 0.75)),
        )
    if col_type == "currency":
        return clean_currency(series)
    if col_type == "integer":
        return clean_integer(series, strip_units=rule.get("strip_units"))
    if col_type == "date":
        # If validation rules will quarantine out-of-bounds dates in Step 4, parse without
        # dropping bounds in Step 3 so Step 4 can record the exact out-of-bounds reason.
        has_validation_bounds = "min_date" in validation_rule or "max_date" in validation_rule
        min_d = None if has_validation_bounds else rule.get("min_date")
        max_d = None if has_validation_bounds else rule.get("max_date")
        return clean_date(
            series,
            dayfirst=bool(rule.get("dayfirst", True)),
            min_date=min_d,
            max_date=max_d,
        )
    raise ValueError(f"Unsupported column type: {col_type}")


def _validate_and_quarantine(
    df: pd.DataFrame,
    config: dict[str, Any],
    unparseable_masks: dict[str, pd.Series],
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, int]]:
    """Validate rows against config rules and move impossible rows to quarantine."""
    validation_cfg: dict[str, dict[str, Any]] = config.get("validation", {})
    columns_cfg: dict[str, dict[str, Any]] = config.get("columns", {})

    if len(df) == 0:
        empty_q = pd.DataFrame(columns=list(df.columns) + ["reject_reason"])
        return df.copy(), empty_q, {}

    reasons = pd.Series("", index=df.index, dtype="object")

    def _append_reason(mask: pd.Series, label: str) -> None:
        nonlocal reasons
        if not mask.any():
            return
        has_prev = reasons != ""
        updated = np.where(
            mask,
            np.where(has_prev, reasons + "; " + label, label),
            reasons,
        )
        reasons = pd.Series(updated, index=df.index, dtype="object")

    for col, vrule in validation_cfg.items():
        if col not in df.columns:
            continue
        series = df[col]
        col_type = columns_cfg.get(col, {}).get("type")

        if vrule.get("required"):
            _append_reason(series.isna(), f"{col}_missing")

        if vrule.get("quarantine_unparseable") and col in unparseable_masks:
            aligned_unparseable = unparseable_masks[col].reindex(df.index, fill_value=False)
            _append_reason(aligned_unparseable, f"{col}_unparseable")

        if "min" in vrule and col_type in {"currency", "integer"}:
            min_val = vrule["min"]
            numeric = pd.to_numeric(series, errors="coerce")
            _append_reason(numeric.notna() & (numeric < min_val), f"{col}_below_min({min_val})")

        if "max" in vrule and col_type in {"currency", "integer"}:
            max_val = vrule["max"]
            numeric = pd.to_numeric(series, errors="coerce")
            _append_reason(numeric.notna() & (numeric > max_val), f"{col}_above_max({max_val})")

        if "min_date" in vrule and col_type == "date":
            min_ts = resolve_date_bound(vrule["min_date"])
            if min_ts is not None:
                dt = pd.to_datetime(series, errors="coerce")
                _append_reason(
                    dt.notna() & (dt < min_ts),
                    f"{col}_before_min_date({vrule['min_date']})",
                )

        if "max_date" in vrule and col_type == "date":
            max_ts = resolve_date_bound(vrule["max_date"])
            if max_ts is not None:
                dt = pd.to_datetime(series, errors="coerce")
                _append_reason(
                    dt.notna() & (dt > max_ts),
                    f"{col}_after_max_date({vrule['max_date']})",
                )

    fail_mask = reasons != ""
    quarantined = df.loc[fail_mask].copy()
    quarantined["reject_reason"] = reasons.loc[fail_mask].astype("string")
    valid_df = df.loc[~fail_mask].copy()

    reason_counts = (
        quarantined["reject_reason"].value_counts().to_dict() if len(quarantined) > 0 else {}
    )
    return valid_df, quarantined, {str(k): int(v) for k, v in reason_counts.items()}


def _enforce_dtypes_and_order(df: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    """Enforce final target dtypes and configured column ordering."""
    out = df.copy()
    columns_cfg: dict[str, dict[str, Any]] = config.get("columns", {})

    for col, rule in columns_cfg.items():
        if col not in out.columns:
            continue
        col_type = rule["type"]
        if col_type in {"id", "text", "phone_ke", "email", "category"}:
            out[col] = out[col].astype("string")
        elif col_type == "currency":
            out[col] = pd.to_numeric(out[col], errors="coerce").astype("float64")
        elif col_type == "integer":
            out[col] = pd.to_numeric(out[col], errors="coerce").astype("Int64")
        elif col_type == "date":
            out[col] = pd.to_datetime(out[col], errors="coerce")

    for col in out.columns:
        if col.endswith("_imputed") or col.endswith("_outlier"):
            out[col] = out[col].fillna(False).astype(bool)

    desired_order = config.get("column_order")
    if desired_order:
        ordered = [c for c in desired_order if c in out.columns]
        remaining = [c for c in out.columns if c not in ordered]
        out = out[ordered + remaining]

    return out.reset_index(drop=True)


def clean_dataset(df: pd.DataFrame, config: dict[str, Any]) -> CleaningResult:
    """Execute the 8-step config-driven data cleaning pipeline on a copy of `df`.

    Step execution order is fixed and intentional:
        1. Standardise column names to snake_case — ensures config keys match regardless
           of messy header casing/spacing/punctuation.
        2. Trim whitespace & convert disguised-missing tokens to real NA — tokens like
           "N/A" or "-" must become true NA BEFORE numeric/date parsing or duplicate
           scoring, otherwise they look like invalid strings or false non-null values.
        3. Type-specific normalisation per column — standardises casing, phone numbers,
           currencies, integers, categories, and dates so equivalent records align.
        4. Validate & quarantine impossible rows — catches negative/absurd amounts,
           impossible dates, and out-of-range values BEFORE deduplication and imputation
           so corrupted rows do not skew medians/modes or win near-duplicate ties.
        5. Deduplicate (exact, then near-duplicate keeping most complete) — must run
           AFTER normalisation (or near-duplicates differing in phone format/casing are
           missed) and BEFORE imputation (or imputed values create false duplicates
           and inflate completeness scores).
        6. Handle missing values per column strategy — runs on clean, deduplicated rows
           so group medians/modes are accurate, adding '<col>_imputed' flags.
        7. Flag outliers (IQR method, flag only) — runs AFTER validation and imputation
           so fences reflect valid cleaned distributions without removing extreme orders.
        8. Enforce final dtypes and column order — guarantees consistent downstream schema.

    Args:
        df: Input DataFrame (never mutated).
        config: Cleaning configuration dictionary.

    Returns:
        CleaningResult containing clean_df, quarantine_df, and structured report.

    Raises:
        ConfigError: If the configuration is invalid or references missing columns.
    """
    # Always work on a deep copy so the caller's DataFrame is never mutated.
    work_df = df.copy(deep=True)
    rows_in = len(work_df)
    steps: list[dict[str, Any]] = []
    warnings: list[str] = []

    # ------------------------------------------------------------------
    # Step 1: Standardise column names to snake_case
    # ------------------------------------------------------------------
    raw_cols = [str(c) for c in work_df.columns]
    snake_cols = standardise_column_names(raw_cols)
    header_changes = sum(1 for raw, clean in zip(raw_cols, snake_cols) if raw != clean)
    work_df.columns = snake_cols

    # Validate config right after header standardisation so every problem is reported upfront.
    validate_config(config, work_df.columns)

    steps.append(
        make_step_entry(
            step_number=1,
            step_name="standardise_column_names",
            rows_in=rows_in,
            rows_out=len(work_df),
            cells_changed=header_changes,
            details={"headers_renamed": header_changes},
        )
    )

    missing_tokens = config.get("missing_tokens", DEFAULT_MISSING_TOKENS)

    # Snapshot missing counts before cleaning (including disguised tokens) for reporting.
    pre_missing_detail = count_disguised_tokens(work_df, missing_tokens)
    missing_before = {col: info["total"] for col, info in pre_missing_detail.items()}

    if rows_in == 0:
        warnings.append("Input DataFrame is empty (0 rows); skipping value transformations.")

    # ------------------------------------------------------------------
    # Step 2: Trim whitespace and convert disguised-missing tokens to NA
    # ------------------------------------------------------------------
    s2_in = len(work_df)
    work_df, s2_stats = standardise_missing_tokens(work_df, missing_tokens)
    steps.append(
        make_step_entry(
            step_number=2,
            step_name="trim_and_disguised_missing_to_nan",
            rows_in=s2_in,
            rows_out=len(work_df),
            cells_changed=s2_stats["cells_changed"],
            details={
                "tokens_converted": s2_stats["tokens_converted"],
                "per_column_converted": s2_stats["per_column_converted"],
            },
        )
    )

    # ------------------------------------------------------------------
    # Step 3: Type-specific normalisation per column
    # ------------------------------------------------------------------
    s3_in = len(work_df)
    s3_changed = 0
    s3_per_col: dict[str, dict[str, int]] = {}
    unparseable_masks: dict[str, pd.Series] = {}
    columns_cfg: dict[str, dict[str, Any]] = config.get("columns", {})
    validation_cfg: dict[str, dict[str, Any]] = config.get("validation", {})

    for col, rule in columns_cfg.items():
        if col not in work_df.columns:
            continue
        was_present = work_df[col].notna()
        cleaned_series, col_stats = _apply_column_cleaner(
            work_df[col], rule, validation_cfg.get(col, {})
        )
        work_df[col] = cleaned_series
        unparseable_masks[col] = was_present & cleaned_series.isna()
        s3_changed += col_stats.get("changed", 0)
        s3_per_col[col] = col_stats

    steps.append(
        make_step_entry(
            step_number=3,
            step_name="type_specific_normalisation",
            rows_in=s3_in,
            rows_out=len(work_df),
            cells_changed=s3_changed,
            details={"per_column": s3_per_col},
        )
    )

    # ------------------------------------------------------------------
    # Step 4: Validate and quarantine impossible rows
    # ------------------------------------------------------------------
    s4_in = len(work_df)
    work_df, q_step4, q4_reasons = _validate_and_quarantine(
        work_df, config, unparseable_masks
    )
    steps.append(
        make_step_entry(
            step_number=4,
            step_name="validate_and_quarantine",
            rows_in=s4_in,
            rows_out=len(work_df),
            rows_quarantined=len(q_step4),
            details={"reasons": q4_reasons},
        )
    )

    # ------------------------------------------------------------------
    # Step 5: Deduplicate (exact, then near-duplicate keeping most complete)
    # ------------------------------------------------------------------
    s5_in = len(work_df)
    dedup_subset = config.get("deduplication", {}).get("subset", [])
    work_df, s5_stats = deduplicate(work_df, subset=dedup_subset)
    steps.append(
        make_step_entry(
            step_number=5,
            step_name="deduplicate",
            rows_in=s5_in,
            rows_out=len(work_df),
            duplicates_removed=s5_stats["duplicates_removed"],
            details=s5_stats,
        )
    )

    # ------------------------------------------------------------------
    # Step 6: Handle missing values per column strategy
    # ------------------------------------------------------------------
    s6_in = len(work_df)
    work_df, q_step6, s6_stats = apply_missing_strategies(work_df, config)
    warnings.extend(s6_stats["warnings"])
    steps.append(
        make_step_entry(
            step_number=6,
            step_name="handle_missing_values",
            rows_in=s6_in,
            rows_out=len(work_df),
            cells_changed=s6_stats["cells_changed"],
            rows_quarantined=s6_stats["rows_quarantined"],
            details={"imputed_counts": s6_stats["imputed_counts"]},
        )
    )

    # ------------------------------------------------------------------
    # Step 7: Flag outliers (IQR method, flag only)
    # ------------------------------------------------------------------
    s7_in = len(work_df)
    outliers_cfg = config.get("outliers", {})
    work_df, s7_stats = flag_outliers_iqr(
        work_df,
        columns=outliers_cfg.get("columns", []),
        iqr_multiplier=float(outliers_cfg.get("iqr_multiplier", 1.5)),
    )
    warnings.extend(s7_stats["warnings"])
    steps.append(
        make_step_entry(
            step_number=7,
            step_name="flag_outliers_iqr",
            rows_in=s7_in,
            rows_out=len(work_df),
            details={
                "outlier_counts": s7_stats["outlier_counts"],
                "bounds": s7_stats["bounds"],
            },
        )
    )

    # ------------------------------------------------------------------
    # Step 8: Enforce final dtypes and column order
    # ------------------------------------------------------------------
    s8_in = len(work_df)
    clean_df = _enforce_dtypes_and_order(work_df, config)
    steps.append(
        make_step_entry(
            step_number=8,
            step_name="enforce_dtypes_and_column_order",
            rows_in=s8_in,
            rows_out=len(clean_df),
            details={"columns": list(clean_df.columns)},
        )
    )

    # Combine all quarantined rows from Step 4 and Step 6.
    quarantine_parts = [q for q in (q_step4, q_step6) if len(q) > 0]
    if quarantine_parts:
        quarantine_df = pd.concat(quarantine_parts, ignore_index=True)
    else:
        base_cols = list(clean_df.columns) if len(clean_df.columns) > 0 else list(work_df.columns)
        quarantine_df = pd.DataFrame(columns=base_cols + ["reject_reason"])

    quarantine_reasons = (
        {
            str(k): int(v)
            for k, v in quarantine_df["reject_reason"].value_counts().to_dict().items()
        }
        if len(quarantine_df) > 0
        else {}
    )

    missing_after = {
        str(col): int(clean_df[col].isna().sum())
        for col in missing_before
        if col in clean_df.columns
    }

    duplicates_removed = int(s5_stats["duplicates_removed"])
    rows_out = len(clean_df)
    quarantined_count = len(quarantine_df)

    # Row conservation invariant: no row may leave the dataset silently.
    assert rows_in == rows_out + quarantined_count + duplicates_removed, (
        f"Row conservation violated: {rows_in} != "
        f"{rows_out} + {quarantined_count} + {duplicates_removed}"
    )

    total_cells_changed = sum(step["cells_changed"] for step in steps)

    report: dict[str, Any] = {
        "rows_in": rows_in,
        "rows_out": rows_out,
        "quarantined_count": quarantined_count,
        "duplicates_removed": duplicates_removed,
        "exact_duplicates_removed": int(s5_stats["exact_duplicates_removed"]),
        "near_duplicates_removed": int(s5_stats["near_duplicates_removed"]),
        "total_cells_changed": total_cells_changed,
        "missing_before": missing_before,
        "missing_after": missing_after,
        "imputed_counts": s6_stats["imputed_counts"],
        "quarantine_reasons": quarantine_reasons,
        "outlier_counts": s7_stats["outlier_counts"],
        "warnings": warnings,
        "steps": steps,
    }

    return CleaningResult(
        clean_df=clean_df,
        quarantine_df=quarantine_df,
        report=report,
    )
