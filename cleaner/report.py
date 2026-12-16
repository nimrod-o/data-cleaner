"""Structured per-step reporting and Markdown / JSON report builders."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from cleaner.pipeline import CleaningResult


def make_step_entry(
    step_number: int,
    step_name: str,
    rows_in: int,
    rows_out: int,
    cells_changed: int = 0,
    rows_quarantined: int = 0,
    duplicates_removed: int = 0,
    details: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a uniform per-step audit dictionary."""
    return {
        "step_number": int(step_number),
        "step_name": step_name,
        "rows_in": int(rows_in),
        "rows_out": int(rows_out),
        "cells_changed": int(cells_changed),
        "rows_quarantined": int(rows_quarantined),
        "duplicates_removed": int(duplicates_removed),
        "details": details or {},
    }


def build_json_report(result: CleaningResult) -> str:
    """Serialise the structured cleaning report to pretty-printed JSON."""
    return json.dumps(result.report, indent=2, default=str)


def build_markdown_report(result: CleaningResult) -> str:
    """Render a human-readable Markdown report from a CleaningResult."""
    rep = result.report
    lines: list[str] = [
        "# Data Cleaning Report",
        "",
        "## Summary",
        "",
        f"- **Rows in**: {rep['rows_in']}",
        f"- **Rows out (clean)**: {rep['rows_out']}",
        f"- **Rows quarantined**: {rep['quarantined_count']}",
        f"- **Duplicates removed**: {rep['duplicates_removed']} "
        f"(exact: {rep['exact_duplicates_removed']}, near: {rep['near_duplicates_removed']})",
        f"- **Total cells changed**: {rep['total_cells_changed']}",
        "",
        "## Step-by-Step Pipeline Log",
        "",
        "| Step | Name | Rows In | Rows Out | Cells Changed | Quarantined | Duplicates Removed |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]

    for step in rep.get("steps", []):
        lines.append(
            f"| {step['step_number']} | {step['step_name']} | {step['rows_in']} | "
            f"{step['rows_out']} | {step['cells_changed']} | {step['rows_quarantined']} | "
            f"{step['duplicates_removed']} |"
        )

    lines.extend(["", "## Missing Values: Before vs After", ""])
    missing_before: dict[str, int] = rep.get("missing_before", {})
    missing_after: dict[str, int] = rep.get("missing_after", {})
    all_cols = list(missing_before.keys()) or list(missing_after.keys())
    if all_cols:
        lines.extend(
            [
                "| Column | Missing Before (incl. disguised) | Missing After | Imputed |",
                "| --- | ---: | ---: | ---: |",
            ]
        )
        imputed_counts: dict[str, int] = rep.get("imputed_counts", {})
        for col in all_cols:
            before_n = missing_before.get(col, 0)
            after_n = missing_after.get(col, 0)
            imp_n = imputed_counts.get(col, 0)
            lines.append(f"| `{col}` | {before_n} | {after_n} | {imp_n} |")
    else:
        lines.append("_No columns present._")

    lines.extend(["", "## Quarantined Rows by Reason", ""])
    reasons: dict[str, int] = rep.get("quarantine_reasons", {})
    if reasons:
        lines.extend(["| Reason | Count |", "| --- | ---: |"])
        for reason, count in sorted(reasons.items(), key=lambda kv: (-kv[1], kv[0])):
            lines.append(f"| `{reason}` | {count} |")
    else:
        lines.append("_No rows quarantined._")

    outliers: dict[str, int] = rep.get("outlier_counts", {})
    if outliers:
        lines.extend(["", "## Outliers Flagged (IQR, Kept in Dataset)", ""])
        lines.extend(["| Column | Flagged Outliers |", "| --- | ---: |"])
        for col, count in outliers.items():
            lines.append(f"| `{col}` | {count} |")

    warnings: list[str] = rep.get("warnings", [])
    if warnings:
        lines.extend(["", "## Warnings", ""])
        for w in warnings:
            lines.append(f"- {w}")

    lines.append("")
    return "\n".join(lines)
