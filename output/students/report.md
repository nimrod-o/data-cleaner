# Data Cleaning Report

## Summary

- **Rows in**: 64
- **Rows out (clean)**: 57
- **Rows quarantined**: 3
- **Duplicates removed**: 4 (exact: 2, near: 2)
- **Total cells changed**: 254

## Step-by-Step Pipeline Log

| Step | Name | Rows In | Rows Out | Cells Changed | Quarantined | Duplicates Removed |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | standardise_column_names | 64 | 64 | 6 | 0 | 0 |
| 2 | trim_and_disguised_missing_to_nan | 64 | 64 | 49 | 0 | 0 |
| 3 | type_specific_normalisation | 64 | 64 | 195 | 0 | 0 |
| 4 | validate_and_quarantine | 64 | 61 | 0 | 3 | 0 |
| 5 | deduplicate | 61 | 57 | 0 | 0 | 4 |
| 6 | handle_missing_values | 57 | 57 | 4 | 0 | 0 |
| 7 | flag_outliers_iqr | 57 | 57 | 0 | 0 | 0 |
| 8 | enforce_dtypes_and_column_order | 57 | 57 | 0 | 0 | 0 |

## Missing Values: Before vs After

| Column | Missing Before (incl. disguised) | Missing After | Imputed |
| --- | ---: | ---: | ---: |
| `student_name` | 0 | 0 | 0 |
| `admission_no` | 0 | 0 | 0 |
| `course` | 3 | 0 | 2 |
| `phone` | 1 | 2 | 0 |
| `date_of_birth` | 0 | 0 | 0 |
| `fee_paid` | 2 | 0 | 2 |

## Quarantined Rows by Reason

| Reason | Count |
| --- | ---: |
| `date_of_birth_after_max_date(2012-12-31)` | 1 |
| `date_of_birth_unparseable` | 1 |
| `fee_paid_below_min(0)` | 1 |

## Outliers Flagged (IQR, Kept in Dataset)

| Column | Flagged Outliers |
| --- | ---: |
| `fee_paid` | 1 |
