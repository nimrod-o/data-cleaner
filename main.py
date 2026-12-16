"""CLI entry point for the config-driven Data Cleaning Pipeline."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from cleaner import CleaningResult, ConfigError, clean_dataset, load_config
from cleaner.config import DEFAULT_MISSING_TOKENS
from cleaner.missing import count_disguised_tokens
from cleaner.report import build_json_report, build_markdown_report
from generate_data import generate_all_datasets


def read_csv_safe(path: str | Path) -> pd.DataFrame:
    """Read a CSV safely with UTF-8 -> latin-1 fallback while preserving raw string tokens.

    Uses na_values=[''] and keep_default_na=False so empty CSV cells become real NaN
    while disguised missing tokens ('N/A', 'null', 'None', '-', etc.) and leading
    zeros in phone numbers remain intact for profiling and Step 2 reporting.
    """
    csv_path = Path(path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Input file not found: {csv_path}")

    try:
        return pd.read_csv(
            csv_path,
            dtype=str,
            na_values=[""],
            keep_default_na=False,
            encoding="utf-8",
        )
    except UnicodeDecodeError:
        print(
            f"Warning: '{csv_path}' is not valid UTF-8; falling back to latin-1 encoding.",
            file=sys.stderr,
        )
        return pd.read_csv(
            csv_path,
            dtype=str,
            na_values=[""],
            keep_default_na=False,
            encoding="latin-1",
        )


def _sample_inconsistent_values(series: pd.Series, limit: int = 5) -> list[str]:
    """Return a short sample of raw values showing whitespace/casing/format inconsistencies."""
    non_null = series.dropna().astype(str)
    if non_null.empty:
        return []
    unique_vals = non_null.unique().tolist()
    # Prioritise values with outer/inner extra spaces, all-caps, lowercase, or punctuation noise.
    scored: list[tuple[int, str]] = []
    for val in unique_vals:
        score = 0
        if val != val.strip():
            score += 3
        if "  " in val:
            score += 3
        if val.isupper() or val.islower():
            score += 2
        if any(ch in val for ch in ("/", "-", ",", "?", "Ksh", "KES")):
            score += 1
        if score > 0:
            scored.append((score, val))
    scored.sort(key=lambda item: (-item[0], item[1]))
    picked = [repr(val) for _, val in scored[:limit]]
    if not picked:
        picked = [repr(val) for val in unique_vals[:limit]]
    return picked


def run_profile(input_path: str | Path) -> int:
    """Print a pre-cleaning data quality audit for the given CSV file."""
    try:
        df = read_csv_safe(input_path)
    except (FileNotFoundError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    missing_info = count_disguised_tokens(df, DEFAULT_MISSING_TOKENS)
    exact_dups = int(df.duplicated(keep="first").sum())

    print(f"=== Data Profile: {input_path} ===")
    print(f"Rows: {len(df)} | Columns: {len(df.columns)} | Exact duplicate rows: {exact_dups}")
    print("\nPer-column summary:")
    print(
        f"{'Column':<22} {'Real NaN':>8} {'Disguised':>9} {'Total Miss':>10} {'Distinct':>9}  Sample Inconsistent"
    )
    print("-" * 100)
    for col in df.columns:
        info = missing_info[str(col)]
        distinct_n = int(df[col].nunique(dropna=True))
        samples = ", ".join(_sample_inconsistent_values(df[col], limit=3))
        print(
            f"{str(col):<22} {info['real_nan']:>8} {info['disguised']:>9} "
            f"{info['total']:>10} {distinct_n:>9}  {samples}"
        )
    return 0


def _prepare_csv_export(df: pd.DataFrame) -> pd.DataFrame:
    """Format datetime columns as ISO YYYY-MM-DD strings before writing CSV."""
    out = df.copy()
    for col in out.columns:
        if pd.api.types.is_datetime64_any_dtype(out[col]):
            out[col] = out[col].dt.strftime("%Y-%m-%d")
    return out


def _print_clean_summary(result: CleaningResult, out_dir: Path) -> None:
    """Print a concise terminal summary of the cleaning run."""
    rep = result.report
    print(f"\n=== Cleaning Summary ({out_dir}) ===")
    print(
        f"Rows in: {rep['rows_in']} -> Clean: {rep['rows_out']} | "
        f"Quarantined: {rep['quarantined_count']} | "
        f"Duplicates removed: {rep['duplicates_removed']} "
        f"(exact={rep['exact_duplicates_removed']}, near={rep['near_duplicates_removed']})"
    )
    print(f"Total cells changed: {rep['total_cells_changed']}")
    if rep["quarantine_reasons"]:
        print("Quarantine reasons:", rep["quarantine_reasons"])
    if rep["imputed_counts"]:
        non_zero_imp = {k: v for k, v in rep["imputed_counts"].items() if v > 0}
        print("Values imputed:", non_zero_imp or rep["imputed_counts"])
    if rep["outlier_counts"]:
        print("Outliers flagged (kept):", rep["outlier_counts"])
    for warning in rep.get("warnings", []):
        print(f"Warning: {warning}")


def run_clean(input_path: str | Path, config_path: str | Path, out_dir: str | Path) -> int:
    """Load CSV + config, run clean_dataset(), write outputs, and print summary."""
    try:
        df = read_csv_safe(input_path)
        config = load_config(config_path)
        result = clean_dataset(df, config)
    except (FileNotFoundError, ConfigError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    _prepare_csv_export(result.clean_df).to_csv(out_path / "clean.csv", index=False, encoding="utf-8")
    _prepare_csv_export(result.quarantine_df).to_csv(
        out_path / "quarantine.csv", index=False, encoding="utf-8"
    )
    (out_path / "report.md").write_text(build_markdown_report(result), encoding="utf-8")
    (out_path / "report.json").write_text(build_json_report(result), encoding="utf-8")

    _print_clean_summary(result, out_path)
    return 0


def _values_equal(clean_val: Any, gt_val: Any) -> bool:
    """Compare a cleaned cell value and ground-truth cell value accurately."""
    if pd.isna(clean_val) and pd.isna(gt_val):
        return True
    if pd.isna(clean_val) or pd.isna(gt_val):
        return False
    # Compare numeric values tolerantly when both parse as floats (e.g., 1500 vs 1500.0).
    try:
        f_clean = float(clean_val)
        f_gt = float(gt_val)
        return bool(np.isclose(f_clean, f_gt, rtol=1e-6, atol=1e-4))
    except (ValueError, TypeError):
        pass
    return str(clean_val).strip() == str(gt_val).strip()


def run_evaluate(
    clean_path: str | Path = "output/clean.csv",
    ground_truth_path: str | Path = "data/ground_truth_clean.csv",
    defects_path: str | Path = "data/defects_injected.json",
    quarantine_path: str | Path = "output/quarantine.csv",
    report_path: str | Path = "output/report.json",
) -> int:
    """Evaluate cleaned orders against ground_truth_clean.csv and defects_injected.json."""
    for p in (clean_path, ground_truth_path, defects_path):
        if not Path(p).exists():
            print(f"Error: Required evaluation file not found: {p}", file=sys.stderr)
            return 1

    clean_df = pd.read_csv(clean_path, dtype=str, na_values=[""], keep_default_na=False)
    gt_df = pd.read_csv(ground_truth_path, dtype=str, na_values=[""], keep_default_na=False)
    defects = json.loads(Path(defects_path).read_text(encoding="utf-8"))
    report = (
        json.loads(Path(report_path).read_text(encoding="utf-8"))
        if Path(report_path).exists()
        else {}
    )
    quarantine_df = (
        pd.read_csv(quarantine_path, dtype=str, na_values=[""], keep_default_na=False)
        if Path(quarantine_path).exists()
        else pd.DataFrame()
    )

    merged = gt_df.merge(clean_df, on="order_id", suffixes=("_gt", "_clean"), how="inner")
    gt_ids = set(gt_df["order_id"])
    clean_ids = set(clean_df["order_id"])
    quarantined_ids = gt_ids - clean_ids
    extra_ids = clean_ids - gt_ids

    print("\n=== Evaluation Against Ground Truth (orders) ===")
    print(
        f"Ground truth orders: {len(gt_df)} | Cleaned rows: {len(clean_df)} | "
        f"Matched by order_id: {len(merged)}"
    )
    print(
        f"Ground-truth orders absent from clean.csv (quarantined): {len(quarantined_ids)} | "
        f"Extra unexpected IDs: {len(extra_ids)}"
    )

    compare_cols = [c for c in gt_df.columns if c != "order_id" and f"{c}_clean" in merged.columns]
    mismatches: list[tuple[str, str, Any, Any]] = []
    col_stats: list[tuple[str, int, int, int, float]] = []

    print("\nPer-column accuracy (excluding imputed cells):")
    print(f"{'Column':<20} {'Evaluated':>10} {'Imputed':>8} {'Matches':>9} {'Accuracy':>9}")
    print("-" * 64)
    for col in compare_cols:
        imp_col = f"{col}_imputed"
        if imp_col in merged.columns:
            is_imputed = merged[imp_col].astype(str).str.lower() == "true"
        else:
            is_imputed = pd.Series(False, index=merged.index)

        eval_df = merged.loc[~is_imputed]
        evaluated_n = len(eval_df)
        imputed_n = int(is_imputed.sum())
        matches = 0
        for order_id, c_val, g_val in zip(
            eval_df["order_id"], eval_df[f"{col}_clean"], eval_df[f"{col}_gt"]
        ):
            if _values_equal(c_val, g_val):
                matches += 1
            else:
                mismatches.append((col, str(order_id), c_val, g_val))

        acc = (matches / evaluated_n * 100.0) if evaluated_n > 0 else 100.0
        col_stats.append((col, evaluated_n, imputed_n, matches, acc))
        print(f"{col:<20} {evaluated_n:>10} {imputed_n:>8} {matches:>9} {acc:>8.2f}%")

    # Account honestly for injected defects fixed vs missed.
    actual = defects.get("actual_counts", {})
    injected_impossible = (
        actual.get("amount_impossible", 0)
        + actual.get("quantity_impossible", 0)
        + actual.get("date_impossible", 0)
        + actual.get("date_future", 0)
        + actual.get("age_impossible", 0)
    )
    injected_dups = actual.get("exact_duplicates", 0) + actual.get("near_duplicates", 0)
    removed_dups = report.get("duplicates_removed", 0)
    quarantined_n = len(quarantine_df)

    total_mismatches = len(mismatches)
    mismatch_by_col: dict[str, int] = {}
    for col, _, _, _ in mismatches:
        mismatch_by_col[col] = mismatch_by_col.get(col, 0) + 1

    print("\nDefect resolution summary:")
    print(
        f"- Duplicates injected: {injected_dups} | Removed by pipeline: {removed_dups}"
    )
    print(
        f"- Impossible rows injected: {injected_impossible} | "
        f"Quarantined by pipeline: {quarantined_n}"
    )
    print(
        f"- Non-imputed cell mismatches remaining in matched rows: {total_mismatches} "
        "(primarily unrecoverable invalid phones/emails converted to NaN)"
    )

    if mismatches:
        print("\nBiggest remaining mismatches (by column count, with examples):")
        for col, m_count in sorted(mismatch_by_col.items(), key=lambda kv: -kv[1])[:5]:
            examples = [m for m in mismatches if m[0] == col][:3]
            ex_str = "; ".join(
                f"{oid}: clean={c_val!r} vs gt={g_val!r}" for _, oid, c_val, g_val in examples
            )
            print(f"  - {col} ({m_count} mismatches): {ex_str}")

    return 0


def build_parser() -> argparse.ArgumentParser:
    """Create the top-level argparse CLI parser with subcommands."""
    parser = argparse.ArgumentParser(
        description="Reusable config-driven Data Cleaning Pipeline (Kenyan SME orders & students)."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_gen = sub.add_parser("generate", help="Generate raw messy datasets and ground truth.")
    p_gen.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")

    p_prof = sub.add_parser("profile", help="Print pre-cleaning quality audit of a CSV.")
    p_prof.add_argument("--input", required=True, help="Path to raw CSV file.")

    p_clean = sub.add_parser("clean", help="Clean a CSV dataset using a JSON config.")
    p_clean.add_argument("--input", required=True, help="Path to raw CSV file.")
    p_clean.add_argument("--config", required=True, help="Path to JSON config file.")
    p_clean.add_argument("--out-dir", default="output", help="Output directory (default: output/).")

    sub.add_parser("evaluate", help="Compare output/clean.csv against ground_truth_clean.csv.")
    sub.add_parser("all", help="Run generate -> profile -> clean -> evaluate end-to-end.")

    return parser


def main(argv: list[str] | None = None) -> int:
    """Dispatch CLI subcommands."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "generate":
        paths = generate_all_datasets(seed=args.seed)
        for label, path in paths.items():
            print(f"Generated {label}: {path}")
        return 0

    if args.command == "profile":
        return run_profile(args.input)

    if args.command == "clean":
        return run_clean(args.input, args.config, args.out_dir)

    if args.command == "evaluate":
        return run_evaluate()

    if args.command == "all":
        paths = generate_all_datasets(seed=42)
        for label, path in paths.items():
            print(f"Generated {label}: {path}")
        if run_profile("data/raw/messy_orders.csv") != 0:
            return 1
        if run_clean("data/raw/messy_orders.csv", "configs/orders.json", "output") != 0:
            return 1
        return run_evaluate()

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
