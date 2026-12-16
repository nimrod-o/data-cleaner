"""Unit and integration tests for the config-driven data cleaning pipeline."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import pytest

from cleaner import CleaningResult, ConfigError, clean_dataset, load_config
from cleaner.dates import clean_date
from cleaner.duplicates import deduplicate
from cleaner.numeric import clean_currency, clean_integer
from cleaner.phone import clean_phone_ke
from cleaner.text import clean_category, clean_email, clean_text
from main import read_csv_safe


@pytest.mark.parametrize(
    ("raw_phone", "expected"),
    [
        ("0712345678", "+254712345678"),
        ("712345678", "+254712345678"),
        ("+254712345678", "+254712345678"),
        ("254712345678", "+254712345678"),
        ("0712 345 678", "+254712345678"),
        ("0712-345-678", "+254712345678"),
        ("0112345678", "+254112345678"),
        ("+254 112 345 678", "+254112345678"),
        ("07123456789", pd.NA),  # too long
        ("0712", pd.NA),  # too short
        ("020-2345678", pd.NA),  # landline
        ("0800123456", pd.NA),  # non-mobile prefix
        (None, pd.NA),
    ],
)
def test_phone_ke_normalisation(raw_phone: str | None, expected: object) -> None:
    """Valid Kenyan mobile formats normalise to +254XXXXXXXXX; invalid numbers become NA."""
    s = pd.Series([raw_phone], dtype=object)
    cleaned, stats = clean_phone_ke(s)
    if pd.isna(expected):
        assert pd.isna(cleaned.iloc[0])
        if raw_phone is not None:
            assert stats["invalid"] == 1
    else:
        assert cleaned.iloc[0] == expected
        assert stats["invalid"] == 0


@pytest.mark.parametrize(
    ("raw_amount", "expected"),
    [
        ("KES 1,500", 1500.0),
        ("Ksh1500", 1500.0),
        ("1,500.00", 1500.0),
        ("1500/=", 1500.0),
        ("1.5k", 1500.0),
        ("2.25K", 2250.0),
        ("3500", 3500.0),
        ("-500", -500.0),
        ("not-a-price", np.nan),
    ],
)
def test_currency_parsing(raw_amount: str, expected: float) -> None:
    """Currency cleaner strips KES/Ksh/commas/'/=' and scales 'k' suffixes."""
    s = pd.Series([raw_amount], dtype=object)
    cleaned, stats = clean_currency(s)
    if np.isnan(expected):
        assert pd.isna(cleaned.iloc[0])
        assert stats["invalid"] == 1
    else:
        assert cleaned.iloc[0] == pytest.approx(expected)
        assert stats["invalid"] == 0


def test_integer_parsing_with_words_floats_and_units() -> None:
    """Integer cleaner handles float strings, number words, and configured unit suffixes."""
    raw = pd.Series(["2.0", "two", "twenty-five", "25 yrs", "2.5", "bad"], dtype=object)
    cleaned, stats = clean_integer(raw, strip_units=["yrs", "years"])
    assert cleaned.iloc[0] == 2
    assert cleaned.iloc[1] == 2
    assert cleaned.iloc[2] == 25
    assert cleaned.iloc[3] == 25
    assert pd.isna(cleaned.iloc[4])
    assert pd.isna(cleaned.iloc[5])
    assert stats["invalid"] == 2


def test_mixed_date_parsing_and_impossible_date() -> None:
    """Date cleaner parses Kenyan/ISO/US unambiguous formats and coerces impossible dates."""
    raw = pd.Series(
        [
            "2025-03-14",
            "14/03/2025",
            "14-03-2025",
            "03/14/2025",
            "14 Mar 2025",
            "March 14, 2025",
            "2025-12-07",  # ISO must stay Dec 7 even with dayfirst=True
            "31/02/2025",  # impossible calendar date
            "2099-01-01",  # out of bounds when max_date='today'
        ],
        dtype=object,
    )
    cleaned, stats = clean_date(raw, dayfirst=True, min_date="2020-01-01", max_date="today")
    expected_march = pd.Timestamp("2025-03-14")
    for idx in range(6):
        assert cleaned.iloc[idx] == expected_march
    assert cleaned.iloc[6] == pd.Timestamp("2025-12-07")
    assert pd.isna(cleaned.iloc[7])
    assert pd.isna(cleaned.iloc[8])
    assert stats["invalid"] == 1
    assert stats["out_of_bounds"] == 1


def test_fuzzy_county_matching() -> None:
    """Category cleaner maps aliases and close typos to canonical county names."""
    canonical = ["Nairobi", "Mombasa", "Kisumu", "Nakuru", "Kiambu"]
    aliases = {
        "nbi": "Nairobi",
        "nakuru cnty": "Nakuru",
        "kiambu county": "Kiambu",
    }
    raw = pd.Series(
        ["nairobi", "NAIROBI ", "Nbi", "Nakuru Cnty", "Mombassa", "Kiambu County", "kisumu", "Atlantis"],
        dtype=object,
    )
    cleaned, stats = clean_category(raw, canonical=canonical, aliases=aliases, cutoff=0.72)
    assert list(cleaned.iloc[:7]) == [
        "Nairobi",
        "Nairobi",
        "Nairobi",
        "Nakuru",
        "Mombasa",
        "Kiambu",
        "Kisumu",
    ]
    assert pd.isna(cleaned.iloc[7])
    assert stats["invalid"] == 1


def test_text_and_email_cleaning() -> None:
    """Text cleaner strips titles and normalises whitespace; email rejects invalid syntax."""
    names, _ = clean_text(
        pd.Series(["  Mr.  JOHN   kamau ", "mrs. mary wanjiku"], dtype=object),
        case="title",
        strip_prefixes=["Mr.", "Mrs."],
    )
    assert list(names) == ["John Kamau", "Mary Wanjiku"]

    emails, estats = clean_email(
        pd.Series(["  JOHN@Example.COM ", "mary.gmail.com", "a@gmail,com"], dtype=object)
    )
    assert emails.iloc[0] == "john@example.com"
    assert pd.isna(emails.iloc[1])
    assert pd.isna(emails.iloc[2])
    assert estats["invalid"] == 2


def test_near_duplicate_keeps_most_complete_row() -> None:
    """Near-duplicate detection keeps the record with more non-null fields."""
    df = pd.DataFrame(
        {
            "order_id": ["ORD-1", "ORD-1", "ORD-2", "ORD-2"],
            "customer_name": ["John Kamau", "John Kamau", "Mary Wanjiku", "Mary Wanjiku"],
            "email": [pd.NA, "john@example.com", "mary@example.com", pd.NA],
            "notes": [pd.NA, "Gate 3", "Call first", pd.NA],
        }
    )
    deduped, stats = deduplicate(df, subset=["order_id"])
    assert len(deduped) == 2
    assert stats["near_duplicates_removed"] == 2
    ord1 = deduped.loc[deduped["order_id"] == "ORD-1"].iloc[0]
    ord2 = deduped.loc[deduped["order_id"] == "ORD-2"].iloc[0]
    assert ord1["email"] == "john@example.com"
    assert ord2["email"] == "mary@example.com"


def _minimal_pipeline_config() -> dict:
    """Shared tiny config for end-to-end pipeline behavior tests."""
    return {
        "missing_tokens": ["", "N/A", "-", "unknown"],
        "columns": {
            "order_id": {"type": "id", "missing_strategy": "drop_row"},
            "customer_name": {
                "type": "text",
                "case": "title",
                "strip_prefixes": ["Mr."],
                "missing_strategy": "keep",
            },
            "phone": {"type": "phone_ke", "missing_strategy": "keep"},
            "category": {
                "type": "category",
                "canonical": ["Electronics", "Groceries"],
                "aliases": {"elec": "Electronics"},
                "missing_strategy": "fill_mode",
            },
            "amount": {"type": "currency", "missing_strategy": "fill_median_by:category"},
            "order_date": {"type": "date", "dayfirst": True, "missing_strategy": "keep"},
        },
        "validation": {
            "amount": {"min": 1, "max": 100000},
            "order_date": {"min_date": "2020-01-01", "max_date": "today", "quarantine_unparseable": True},
        },
        "deduplication": {"subset": ["order_id"]},
        "outliers": {"columns": ["amount"], "iqr_multiplier": 1.5},
    }


def test_imputation_flags_non_mutation_and_idempotency() -> None:
    """Pipeline adds *_imputed flags, never mutates input df, and is idempotent."""
    raw = pd.DataFrame(
        {
            "Order ID": [" ord-1 ", "ORD-1", "ORD-2", "ORD-3", "ORD-4", "ORD-5"],
            "Customer Name ": ["Mr. john  kamau", "JOHN KAMAU", "Mary Wanjiku", "Peter O", "Ann M", "Bob K"],
            "Phone": ["0712345678", pd.NA, "712000111", "0711222333", "0722333444", "0733444555"],
            "Category": ["elec", "Electronics", "N/A", "Groceries", "Electronics", "Groceries"],
            "Amount": ["KES 1,000", "1000", "unknown", "500", "2k", "1.5k"],
            "Order Date": ["14/03/2025", "2025-03-14", "15/03/2025", "2025-03-16", "2025-03-17", "31/02/2025"],
        }
    )
    raw_snapshot = raw.copy(deep=True)
    cfg = _minimal_pipeline_config()

    res1: CleaningResult = clean_dataset(raw, cfg)
    # Input DataFrame must never be mutated.
    assert raw.equals(raw_snapshot)

    # ORD-5 has impossible date 31/02/2025 -> quarantined; ORD-1 dup -> removed.
    assert len(res1.quarantine_df) == 1
    assert res1.quarantine_df.iloc[0]["reject_reason"] == "order_date_unparseable"
    assert res1.report["duplicates_removed"] == 1
    assert len(res1.clean_df) == 4

    # Imputation flags accurately mark imputed cells.
    assert "category_imputed" in res1.clean_df.columns
    assert "amount_imputed" in res1.clean_df.columns
    ord2 = res1.clean_df.loc[res1.clean_df["order_id"] == "ORD-2"].iloc[0]
    assert bool(ord2["category_imputed"]) is True
    assert bool(ord2["amount_imputed"]) is True

    # Idempotency: cleaning clean_df a second time produces the exact same DataFrame.
    res2: CleaningResult = clean_dataset(res1.clean_df, cfg)
    assert res2.clean_df.equals(res1.clean_df)
    assert len(res2.quarantine_df) == 0
    assert res2.report["duplicates_removed"] == 0


def test_config_error_reports_multiple_problems_at_once() -> None:
    """validate_config / clean_dataset raises a single ConfigError listing all errors."""
    df = pd.DataFrame({"order_id": ["ORD-1"], "amount": ["100"]})
    bad_cfg = {
        "columns": {
            "order_id": {"type": "not_a_real_type", "missing_strategy": "bad_strat"},
            "amnt": {"type": "currency", "missing_strategy": "fill_median_by:nonexistent"},
        }
    }
    with pytest.raises(ConfigError) as exc_info:
        clean_dataset(df, bad_cfg)

    msg = str(exc_info.value)
    assert "not_a_real_type" in msg
    assert "bad_strat" in msg
    assert "amnt" in msg
    assert "did you mean 'amount'" in msg
    assert "nonexistent" in msg


def test_empty_dataframe_and_all_nan_column_handled_gracefully() -> None:
    """Empty DataFrames and 100%-missing columns do not crash median/mode imputation."""
    cfg = {
        "columns": {
            "order_id": {"type": "id", "missing_strategy": "keep"},
            "amount": {"type": "currency", "missing_strategy": "fill_median"},
            "county": {
                "type": "category",
                "canonical": ["Nairobi"],
                "missing_strategy": "fill_mode",
            },
        }
    }
    empty_df = pd.DataFrame(columns=["Order ID", "Amount", "County"])
    res_empty = clean_dataset(empty_df, cfg)
    assert len(res_empty.clean_df) == 0
    assert res_empty.report["rows_in"] == 0

    all_na_df = pd.DataFrame(
        {"Order ID": ["ORD-1", "ORD-2"], "Amount": [np.nan, "N/A"], "County": [np.nan, "-"]}
    )
    res_na = clean_dataset(all_na_df, cfg)
    assert res_na.clean_df["amount"].isna().all()
    assert res_na.clean_df["county"].isna().all()
    assert not res_na.clean_df["amount_imputed"].any()
    assert len(res_na.report["warnings"]) >= 2


def test_reusability_on_generated_orders_and_students_datasets() -> None:
    """The exact same clean_dataset() cleans both orders and students via config alone."""
    orders_df = read_csv_safe("data/raw/messy_orders.csv")
    orders_cfg = load_config("configs/orders.json")
    orders_res = clean_dataset(orders_df, orders_cfg)
    assert orders_res.report["rows_in"] == len(orders_df)
    assert orders_res.report["duplicates_removed"] == 48
    assert orders_res.report["quarantined_count"] == 42

    students_df = read_csv_safe("data/raw/messy_students.csv")
    students_cfg = load_config("configs/students.json")
    students_res = clean_dataset(students_df, students_cfg)
    assert students_res.report["rows_in"] == len(students_df)
    assert students_res.report["duplicates_removed"] == 4
    assert students_res.report["quarantined_count"] == 3
    assert "fee_paid_imputed" in students_res.clean_df.columns
    assert "fee_paid_outlier" in students_res.clean_df.columns


def test_read_csv_safe_latin1_fallback_and_missing_file(tmp_path: Path) -> None:
    """read_csv_safe falls back to latin-1 with a warning and errors cleanly if missing."""
    latin_file = tmp_path / "latin.csv"
    latin_file.write_bytes("name,city\nJos\xe9,Nairobi\n".encode("latin-1"))

    df = read_csv_safe(latin_file)
    assert df.loc[0, "name"] == "José"

    with pytest.raises(FileNotFoundError):
        read_csv_safe(tmp_path / "does_not_exist.csv")
