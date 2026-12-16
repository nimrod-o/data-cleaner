# Config-Driven Data Cleaning Pipeline

A reusable, config-driven data cleaning pipeline written in Python 3.10+ and pandas. Originally built to clean deliberately messy Kenyan SME customer order data, the exact same `clean_dataset(df, config)` pipeline cleans completely different datasets (such as college student records) simply by swapping a JSON configuration file—with zero code changes.

## Project Structure
.
├── main.py                        # CLI entry point (generate, profile, clean, evaluate, all)
├── generate_data.py               # Offline messy dataset generator (orders & students)
├── cleaner/
│   ├── __init__.py                # Exports clean_dataset, CleaningResult, ConfigError
│   ├── config.py                  # Config loading and upfront multi-error validation
│   ├── pipeline.py                # 8-step clean_dataset() orchestrator & CleaningResult
│   ├── missing.py                 # Disguised-token conversion & imputation strategies
│   ├── text.py                    # id, text, email, and fuzzy category cleaners
│   ├── phone.py                   # Kenyan mobile (phone_ke) regex normalisation
│   ├── numeric.py                 # currency ("KES 1,500", "1.5k") and integer cleaners
│   ├── dates.py                   # Mixed-format Kenyan/ISO/US date parsing & bounds
│   ├── duplicates.py              # Exact and near-duplicate removal (most complete wins)
│   ├── outliers.py                # Non-destructive IQR outlier flagging
│   └── report.py                  # Structured JSON and Markdown report builders
├── configs/
│   ├── orders.json                # Rules for Kenyan SME orders
│   └── students.json              # Rules for Kenyan college students (reusability proof)
├── data/
│   ├── raw/messy_orders.csv       # Pre-generated messy orders (1,248 rows, seed=42)
│   ├── raw/messy_students.csv     # Pre-generated messy students (64 rows, seed=42)
│   ├── ground_truth_clean.csv     # True clean base orders (1,200 rows)
│   └── defects_injected.json      # Documented rates and exact injected defect counts
├── output/                        # Generated clean.csv, quarantine.csv, report.md, report.json
├── tests/test_cleaning.py         # Pytest unit and integration test suite
└── requirements.txt
```

## Setup

```bash
python -m venv .venv
# On Windows (PowerShell):
.venv\Scripts\Activate.ps1
# On macOS/Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

## Usage Examples

Run the entire workflow end-to-end (generate -> profile -> clean -> evaluate):

```bash
python main.py all
```

Or run individual subcommands:

```bash
# 1. Regenerate synthetic messy datasets (default seed 42)
python main.py generate --seed 42

# 2. Profile a messy CSV before writing/editing a config
python main.py profile --input data/raw/messy_orders.csv

# 3. Clean the Kenyan SME orders dataset
python main.py clean --input data/raw/messy_orders.csv --config configs/orders.json --out-dir output/

# 4. Evaluate cleaned orders against ground truth
python main.py evaluate

# 5. Reuse the exact same code on the students dataset by swapping only the config
python main.py clean --input data/raw/messy_students.csv --config configs/students.json --out-dir output_students/

# 6. Run the automated test suite
pytest -v
```

## Defect Catalogue (`messy_orders.csv`, seed=42)

Generated from 1,200 clean base orders (`data/ground_truth_clean.csv`) plus 48 duplicate rows (1,248 total raw rows in `data/raw/messy_orders.csv`, tracked in `data/defects_injected.json`):

| Defect Type | Configured Rate | Actual Injected Count | Examples |
| --- | ---: | ---: | --- |
| Messy column headers | 100% of headers | 14 headers | `"Customer Name "`, `"PHONE"`, `"Amount (KES)"` |
| Order ID casing/whitespace | ~2.1% | 25 | `" ord-0004 "` |
| Name title prefixes | 8.0% | 96 | `"Mr. John Kamau"`, `"Mrs. Mary Wanjiku"` |
| Name casing & extra spaces | 25.0% | 300 | `"  JOHN   kamau "` |
| Phone format variants | 65.0% | 780 | `"0712345678"`, `"712345678"`, `"254712345678"`, `"0712 345 678"`, `"0712-345-678"` |
| Invalid phones | 2.5% | 30 | `"07123456789"`, `"0712"`, `"020-2345678"` |
| Email casing & whitespace | 20.0% | 240 | `"  ALICE.BARASA5@EXAMPLE.COM "` |
| Invalid emails | 2.5% | 30 | Missing `@`, `"gmail,com"` comma typos |
| County typos & aliases | 30.0% | 360 | `"nairobi"`, `"Nbi"`, `"Nakuru Cnty"`, `"Mombassa"`, `"Kiambu County"`, `"Eldoret"` |
| Product category variants | 25.0% | 300 | `"ELEC"`, `"grocery"`, `"Clothng"`, `"Home and Kitchen"`, `"Stationary"` |
| Payment method variants | 35.0% | 420 | `"mpesa"`, `"M PESA"`, `"Mpesa"`, `"CASH"`, `"Bank transfer"`, `"EFT"` |
| Delivery status variants | 20.0% | 240 | `"DELIVERED "`, `"pendng"`, `"In-Transit"`, `"canceled"` |
| Amount format variants | 50.0% | 600 | `"KES 1,500"`, `"Ksh1500"`, `"1,500.00"`, `"1500/="`, `"1.5k"` |
| Impossible amounts | 0.8% | 10 | `"-500"`, `"0"`, `"99999999"` |
| Plausible extreme outliers | 0.7% | 8 | Bulk printer orders `55,000`–`95,000` KES (flagged, not deleted) |
| Quantity floats / words | 14.0% | 168 | `"2.0"`, `"two"`, `"five"` |
| Impossible quantities | 0.8% | 10 | `0`, `-1`, `-3` |
| Mixed date formats | 60.0% | 720 | `2025-03-14`, `14/03/2025`, `14-03-2025`, `03/14/2025` (day > 12), `"14 Mar 2025"`, `"March 14, 2025"` |
| Impossible calendar dates | 0.5% | 6 | `"31/02/2025"`, `"30/02/2025"` |
| Future dates | 0.5% | 6 | `"2028-05-14"`, `"2029-01-20"` |
| Age units & number words | 15.0% | 180 | `"25 yrs"`, `"twenty-five"` |
| Impossible ages | 0.8% | 10 | `-5`, `0`, `150` |
| Real `NaN` values | 2.5%–25% by col | 534 cells | `email` (96), `county` (36), `amount_kes` (30), `customer_age` (72), `notes` (300) |
| Disguised missing tokens | 2.5% across 6 cols | 180 cells | `""`, `" "`, `"N/A"`, `"n/a"`, `"NA"`, `"null"`, `"None"`, `"-"`, `"--"`, `"?"`, `"unknown"`, `"Not provided"` |
| Exact duplicate rows | 2.0% | 24 rows | Verbatim copies of messy rows |
| Near-duplicate rows | 2.0% | 24 rows | Same order differing in casing/whitespace/phone format, with 2 fewer populated fields |

## Pipeline Step Order and Why It Matters

`clean_dataset(df, config)` enforces an immutable 8-step order and verifies the row conservation invariant (`rows_in == rows_out + quarantined + duplicates_removed`):

1. **Standardise column names to `snake_case`**: Maps messy headers (`"Amount (KES)"`, `"Customer Name "`) to predictable identifiers so every downstream config lookup succeeds.
2. **Trim whitespace & convert disguised-missing tokens to `NA`**: Tokens like `"N/A"`, `"-"`, and `"unknown"` must become true `NA` *before* type parsing, completeness scoring, or imputation—otherwise `"N/A"` looks like a non-null field during duplicate tie-breaking or an unparseable error during numeric parsing.
3. **Type-specific normalisation per column**: Standardises names, Kenyan phone numbers, emails, fuzzy categories, currencies, integers/number words, and mixed dates so logically equivalent values match identically.
4. **Validate and quarantine impossible rows**: Moves rows with impossible quantities (`<= 0`), absurd/negative amounts, out-of-range ages, or impossible/future dates into `quarantine.csv` *before* deduplication and imputation so corrupt rows cannot skew medians/modes or win completeness ties.
5. **Deduplicate (exact, then near-duplicate)**: Runs *after* normalisation (otherwise `"+254712345678"` and `"0712 345 678"` wouldn't match) and *before* imputation (otherwise imputed values would inflate completeness scores and create false duplicates).
6. **Handle missing values per column strategy**: Computes medians/modes only from clean, deduplicated rows, and adds a boolean `<column>_imputed` flag column so imputation is never invisible.
7. **Flag outliers (IQR method)**: Flags plausible extreme values in `<column>_outlier` without deleting valid high-value records.
8. **Enforce final dtypes and column order**: Ensures clean schema consistency (`string`, `float64`, `Int64`, `datetime64`, `bool`) and makes repeated runs idempotent.

## Config Schema Reference

Configs are JSON files validated upfront by `validate_config()` (which reports all errors at once in a single `ConfigError`):

```jsonc
{
  "dataset_name": "descriptive_name",       // Optional metadata label
  "missing_tokens": ["", "N/A", "-", "?"],  // Case-insensitive strings converted to NA in Step 2
  "columns": {
    "<snake_case_col_name>": {
      "type": "id | text | phone_ke | email | category | currency | integer | date",

      // Used when type == "text":
      "case": "title | lower | upper | none",
      "strip_prefixes": ["Mr.", "Mrs."],    // Optional leading titles to remove

      // Used when type == "category":
      "canonical": ["Nairobi", "Mombasa"],  // Required allowed values
      "aliases": {"nbi": "Nairobi"},        // Exact lowercased variant map checked before fuzzy matching
      "cutoff": 0.72,                       // difflib.get_close_matches threshold in (0, 1]

      // Used when type == "integer":
      "strip_units": ["yrs", "years"],      // Optional trailing units stripped before parsing

      // Used when type == "date":
      "dayfirst": true,                     // Default true for Kenyan DD/MM/YYYY dates
      "min_date": "2020-01-01",             // Optional bound if not enforced in validation
      "max_date": "today",                  // ISO date or "today"

      // Missing-value strategy (applies in Step 6):
      // "drop_row" | "keep" | "fill:<constant>" | "fill_median" | "fill_median_by:<col>" | "fill_mode"
      "missing_strategy": "keep"
    }
  },
  "validation": {                           // Step 4 quarantine rules (never silent drops)
    "<col>": {
      "required": true,
      "quarantine_unparseable": true,
      "min": 1,
      "max": 500000,
      "min_date": "2020-01-01",
      "max_date": "today"
    }
  },
  "deduplication": {
    "subset": ["order_id"]                  // Key columns used for near-duplicate matching
  },
  "outliers": {
    "columns": ["amount_kes"],              // Numeric columns flagged via IQR
    "iqr_multiplier": 1.5
  },
  "column_order": ["order_id", "..."]       // Optional final column order
}
```

## Adapting the Pipeline to a New Dataset

1. **Profile the raw file first**:
   ```bash
   python main.py profile --input path/to/new_data.csv
   ```
   Review the standardised `snake_case` column names, disguised missing values, and sample inconsistencies.
2. **Copy an existing config**:
   Copy `configs/students.json` (for small tables) or `configs/orders.json` (for richer schemas) to `configs/my_dataset.json`.
3. **Edit column rules**:
   Update `columns` with your column `type`, canonical category lists/aliases, `missing_strategy`, `validation` bounds, and `deduplication.subset`.
4. **Run and iterate**:
   ```bash
   python main.py clean --input path/to/new_data.csv --config configs/my_dataset.json --out-dir output/
   ```
   Inspect `output/report.md` and `output/quarantine.csv` to tune fuzzy cutoffs, aliases, or validation bounds until clean and quarantine outputs match your domain rules.

## What I Learned

Building this pipeline drove home how much **step ordering** determines correctness in data cleaning. When I initially ran `pd.to_datetime(..., format="mixed", dayfirst=True)` on mixed ISO and Kenyan dates, pandas swapped the month and day on unambiguous `YYYY-MM-DD` strings like `2025-12-07`—catching that with `evaluate` against ground truth taught me to parse unambiguous ISO dates first before falling back to `dayfirst=True`. Similarly, seeing `"USB-C Power Bank"` turn into `"Usb-C Power Bank"` showed why text casing belongs in config (`"case": "none"` for SKUs) rather than being hardcoded. Separating cleaning into pure column-level functions, upfront multi-error config validation, non-destructive flags (`_imputed`, `_outlier`), and explicit quarantine logging turned what usually becomes a fragile one-off notebook into a testable, reusable tool.
