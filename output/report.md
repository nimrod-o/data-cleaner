# Data Cleaning Report

## Summary

- **Rows in**: 1248
- **Rows out (clean)**: 1158
- **Rows quarantined**: 42
- **Duplicates removed**: 48 (exact: 24, near: 24)
- **Total cells changed**: 6218

## Step-by-Step Pipeline Log

| Step | Name | Rows In | Rows Out | Cells Changed | Quarantined | Duplicates Removed |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | standardise_column_names | 1248 | 1248 | 14 | 0 | 0 |
| 2 | trim_and_disguised_missing_to_nan | 1248 | 1248 | 956 | 0 | 0 |
| 3 | type_specific_normalisation | 1248 | 1248 | 4681 | 0 | 0 |
| 4 | validate_and_quarantine | 1248 | 1206 | 0 | 42 | 0 |
| 5 | deduplicate | 1206 | 1158 | 0 | 0 | 48 |
| 6 | handle_missing_values | 1158 | 1158 | 567 | 0 | 0 |
| 7 | flag_outliers_iqr | 1158 | 1158 | 0 | 0 | 0 |
| 8 | enforce_dtypes_and_column_order | 1158 | 1158 | 0 | 0 | 0 |

## Missing Values: Before vs After

| Column | Missing Before (incl. disguised) | Missing After | Imputed |
| --- | ---: | ---: | ---: |
| `order_id` | 0 | 0 | 0 |
| `customer_name` | 0 | 0 | 0 |
| `phone` | 0 | 29 | 0 |
| `email` | 153 | 152 | 0 |
| `county` | 67 | 0 | 64 |
| `product_category` | 0 | 0 | 0 |
| `product` | 0 | 0 | 0 |
| `quantity` | 0 | 0 | 0 |
| `amount_kes` | 31 | 0 | 30 |
| `order_date` | 0 | 0 | 0 |
| `payment_method` | 31 | 0 | 28 |
| `delivery_status` | 32 | 0 | 29 |
| `customer_age` | 108 | 0 | 99 |
| `notes` | 362 | 0 | 317 |

## Quarantined Rows by Reason

| Reason | Count |
| --- | ---: |
| `quantity_below_min(1)` | 10 |
| `amount_kes_below_min(1)` | 8 |
| `customer_age_below_min(15)` | 7 |
| `order_date_after_max_date(today)` | 6 |
| `order_date_unparseable` | 6 |
| `customer_age_above_max(110)` | 3 |
| `amount_kes_above_max(500000)` | 2 |

## Outliers Flagged (IQR, Kept in Dataset)

| Column | Flagged Outliers |
| --- | ---: |
| `amount_kes` | 74 |
