"""Configuration loading and upfront validation for the cleaning pipeline."""

from __future__ import annotations

import difflib
import json
from datetime import date
from pathlib import Path
from typing import Any, Iterable

SUPPORTED_COLUMN_TYPES: frozenset[str] = frozenset(
    {
        "id",
        "text",
        "phone_ke",
        "email",
        "category",
        "currency",
        "integer",
        "date",
    }
)

NUMERIC_COLUMN_TYPES: frozenset[str] = frozenset({"currency", "integer"})
VALID_TEXT_CASES: frozenset[str] = frozenset({"title", "lower", "upper", "none"})
VALID_VALIDATION_KEYS: frozenset[str] = frozenset(
    {"min", "max", "min_date", "max_date", "quarantine_unparseable", "required"}
)

DEFAULT_MISSING_TOKENS: list[str] = [
    "",
    "n/a",
    "na",
    "null",
    "none",
    "-",
    "--",
    "?",
    "unknown",
    "not provided",
]


class ConfigError(ValueError):
    """Raised when a cleaning configuration file or dict has structural or semantic errors."""


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a JSON cleaning configuration from disk.

    Args:
        path: Path to the JSON configuration file.

    Returns:
        Parsed configuration dictionary.

    Raises:
        ConfigError: If the file cannot be read or contains invalid JSON.
    """
    config_path = Path(path)
    if not config_path.exists():
        raise ConfigError(f"Config file not found: {config_path}")

    try:
        raw_text = config_path.read_text(encoding="utf-8")
        data = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise ConfigError(f"Invalid JSON in config '{config_path}': {exc}") from exc
    except OSError as exc:
        raise ConfigError(f"Could not read config '{config_path}': {exc}") from exc

    if not isinstance(data, dict):
        raise ConfigError(f"Config root in '{config_path}' must be a JSON object.")
    return data


def _suggest_column(missing_col: str, available_cols: list[str]) -> str:
    """Return a helpful closest-column suggestion if one exists."""
    if not available_cols:
        return ""
    matches = difflib.get_close_matches(missing_col, available_cols, n=1, cutoff=0.4)
    if matches:
        return f" (did you mean '{matches[0]}'?)"
    return ""


def _is_valid_date_bound(value: Any) -> bool:
    """Return True if value is 'today' or a valid ISO-8601 date string."""
    if not isinstance(value, str):
        return False
    if value.strip().lower() == "today":
        return True
    try:
        date.fromisoformat(value.strip())
        return True
    except ValueError:
        return False


def _validate_missing_strategy(
    col: str,
    strategy: Any,
    col_type: str | None,
    known_columns: set[str],
    errors: list[str],
) -> None:
    """Validate a single column's missing-value strategy."""
    if not isinstance(strategy, str) or not strategy.strip():
        errors.append(f"Column '{col}': missing_strategy must be a non-empty string.")
        return

    if strategy in {"drop_row", "keep", "fill_mode"}:
        return

    if strategy == "fill_median":
        if col_type is not None and col_type not in NUMERIC_COLUMN_TYPES:
            errors.append(
                f"Column '{col}': strategy 'fill_median' requires a numeric type "
                f"(currency/integer), got '{col_type}'."
            )
        return

    if strategy.startswith("fill:"):
        fill_value = strategy[len("fill:") :]
        if fill_value == "":
            errors.append(
                f"Column '{col}': strategy 'fill:<constant>' requires a non-empty constant."
            )
        return

    if strategy.startswith("fill_median_by:"):
        group_col = strategy[len("fill_median_by:") :].strip()
        if not group_col:
            errors.append(
                f"Column '{col}': strategy 'fill_median_by:<column>' requires a group column."
            )
            return
        if col_type is not None and col_type not in NUMERIC_COLUMN_TYPES:
            errors.append(
                f"Column '{col}': strategy '{strategy}' requires a numeric type "
                f"(currency/integer), got '{col_type}'."
            )
        if known_columns and group_col not in known_columns:
            suggestion = _suggest_column(group_col, sorted(known_columns))
            errors.append(
                f"Column '{col}': 'fill_median_by:{group_col}' references unknown "
                f"column '{group_col}'{suggestion}."
            )
        return

    errors.append(
        f"Column '{col}': unknown missing_strategy '{strategy}'. Expected one of: "
        "'drop_row', 'keep', 'fill:<constant>', 'fill_median', "
        "'fill_median_by:<column>', 'fill_mode'."
    )


def validate_config(config: dict[str, Any], df_columns: Iterable[str]) -> None:
    """Validate the cleaning config against schema rules and dataset columns.

    Collects every detected problem before raising a single ConfigError so the
    caller can fix all configuration issues in one pass.

    Args:
        config: Cleaning configuration dictionary.
        df_columns: Standardised (snake_case) column names present in the DataFrame.

    Raises:
        ConfigError: If any configuration error is found.
    """
    errors: list[str] = []
    if not isinstance(config, dict):
        raise ConfigError("Configuration must be a dictionary.")

    available_cols = [str(c) for c in df_columns]
    available_set = set(available_cols)

    columns_cfg = config.get("columns")
    if not isinstance(columns_cfg, dict) or not columns_cfg:
        errors.append("'columns' must be a non-empty dictionary mapping column names to rules.")
        raise ConfigError("Invalid configuration:\n- " + "\n- ".join(errors))

    known_cols_for_refs = available_set if available_set else set(columns_cfg.keys())

    # Validate each configured column rule.
    for col_name, col_rule in columns_cfg.items():
        if available_set and col_name not in available_set:
            suggestion = _suggest_column(col_name, available_cols)
            errors.append(
                f"Column '{col_name}' is configured but absent from dataset{suggestion}."
            )

        if not isinstance(col_rule, dict):
            errors.append(f"Column '{col_name}': rule must be a dictionary.")
            continue

        col_type = col_rule.get("type")
        if col_type not in SUPPORTED_COLUMN_TYPES:
            errors.append(
                f"Column '{col_name}': unknown type '{col_type}'. "
                f"Supported types: {sorted(SUPPORTED_COLUMN_TYPES)}."
            )
            valid_type_for_strategy: str | None = None
        else:
            valid_type_for_strategy = col_type

        if col_type == "text":
            case = col_rule.get("case")
            if case is not None and case not in VALID_TEXT_CASES:
                errors.append(
                    f"Column '{col_name}': invalid text case '{case}'. "
                    f"Expected one of {sorted(VALID_TEXT_CASES)}."
                )
            prefixes = col_rule.get("strip_prefixes")
            if prefixes is not None and (
                not isinstance(prefixes, list) or not all(isinstance(p, str) for p in prefixes)
            ):
                errors.append(f"Column '{col_name}': 'strip_prefixes' must be a list of strings.")

        elif col_type == "category":
            canonical = col_rule.get("canonical")
            if (
                not isinstance(canonical, list)
                or not canonical
                or not all(isinstance(v, str) and v.strip() for v in canonical)
            ):
                errors.append(
                    f"Column '{col_name}': category type requires a non-empty "
                    "'canonical' list of strings."
                )
            aliases = col_rule.get("aliases")
            if aliases is not None and not isinstance(aliases, dict):
                errors.append(f"Column '{col_name}': 'aliases' must be a dictionary.")
            cutoff = col_rule.get("cutoff", 0.75)
            if not isinstance(cutoff, (int, float)) or not (0.0 < float(cutoff) <= 1.0):
                errors.append(
                    f"Column '{col_name}': 'cutoff' must be a number in (0.0, 1.0], got {cutoff!r}."
                )

        elif col_type == "date":
            for bound_key in ("min_date", "max_date"):
                bound_val = col_rule.get(bound_key)
                if bound_val is not None and not _is_valid_date_bound(bound_val):
                    errors.append(
                        f"Column '{col_name}': '{bound_key}' must be ISO YYYY-MM-DD or "
                        f"'today', got {bound_val!r}."
                    )

        strategy = col_rule.get("missing_strategy", "keep")
        _validate_missing_strategy(
            col_name, strategy, valid_type_for_strategy, known_cols_for_refs, errors
        )

    # Validate optional missing_tokens.
    missing_tokens = config.get("missing_tokens")
    if missing_tokens is not None and (
        not isinstance(missing_tokens, list)
        or not all(isinstance(t, str) for t in missing_tokens)
    ):
        errors.append("'missing_tokens' must be a list of strings.")

    # Validate optional validation rules.
    validation_cfg = config.get("validation", {})
    if not isinstance(validation_cfg, dict):
        errors.append("'validation' must be a dictionary mapping column names to rules.")
    else:
        for col_name, rule in validation_cfg.items():
            if known_cols_for_refs and col_name not in known_cols_for_refs:
                suggestion = _suggest_column(col_name, sorted(known_cols_for_refs))
                errors.append(
                    f"Validation rule references unknown column '{col_name}'{suggestion}."
                )
            if not isinstance(rule, dict):
                errors.append(f"Validation rule for '{col_name}' must be a dictionary.")
                continue
            unknown_keys = set(rule.keys()) - VALID_VALIDATION_KEYS
            if unknown_keys:
                errors.append(
                    f"Validation rule for '{col_name}' has unknown keys: {sorted(unknown_keys)}."
                )
            for bound_key in ("min_date", "max_date"):
                if bound_key in rule and not _is_valid_date_bound(rule[bound_key]):
                    errors.append(
                        f"Validation rule for '{col_name}': '{bound_key}' must be "
                        f"ISO YYYY-MM-DD or 'today', got {rule[bound_key]!r}."
                    )

    # Validate optional deduplication config.
    dedup_cfg = config.get("deduplication", {})
    if not isinstance(dedup_cfg, dict):
        errors.append("'deduplication' must be a dictionary.")
    else:
        subset = dedup_cfg.get("subset", [])
        if not isinstance(subset, list) or not all(isinstance(c, str) for c in subset):
            errors.append("'deduplication.subset' must be a list of column names.")
        else:
            for col_name in subset:
                if known_cols_for_refs and col_name not in known_cols_for_refs:
                    suggestion = _suggest_column(col_name, sorted(known_cols_for_refs))
                    errors.append(
                        f"'deduplication.subset' references unknown column "
                        f"'{col_name}'{suggestion}."
                    )

    # Validate optional outliers config.
    outliers_cfg = config.get("outliers", {})
    if not isinstance(outliers_cfg, dict):
        errors.append("'outliers' must be a dictionary.")
    else:
        out_cols = outliers_cfg.get("columns", [])
        if not isinstance(out_cols, list) or not all(isinstance(c, str) for c in out_cols):
            errors.append("'outliers.columns' must be a list of column names.")
        else:
            for col_name in out_cols:
                if known_cols_for_refs and col_name not in known_cols_for_refs:
                    suggestion = _suggest_column(col_name, sorted(known_cols_for_refs))
                    errors.append(
                        f"'outliers.columns' references unknown column '{col_name}'{suggestion}."
                    )
                elif col_name in columns_cfg and isinstance(columns_cfg[col_name], dict):
                    ctype = columns_cfg[col_name].get("type")
                    if ctype in SUPPORTED_COLUMN_TYPES and ctype not in NUMERIC_COLUMN_TYPES:
                        errors.append(
                            f"'outliers.columns' references non-numeric column "
                            f"'{col_name}' (type '{ctype}')."
                        )
        mult = outliers_cfg.get("iqr_multiplier", 1.5)
        if not isinstance(mult, (int, float)) or float(mult) <= 0:
            errors.append(f"'outliers.iqr_multiplier' must be a positive number, got {mult!r}.")

    # Validate optional column_order.
    col_order = config.get("column_order")
    if col_order is not None:
        if not isinstance(col_order, list) or not all(isinstance(c, str) for c in col_order):
            errors.append("'column_order' must be a list of column names.")
        elif known_cols_for_refs:
            for col_name in col_order:
                is_generated_flag = col_name.endswith("_imputed") or col_name.endswith("_outlier")
                if not is_generated_flag and col_name not in known_cols_for_refs:
                    suggestion = _suggest_column(col_name, sorted(known_cols_for_refs))
                    errors.append(
                        f"'column_order' references unknown column '{col_name}'{suggestion}."
                    )

    if errors:
        raise ConfigError("Invalid configuration:\n- " + "\n- ".join(errors))
