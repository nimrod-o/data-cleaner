"""Offline synthetic messy dataset generator for orders and students."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# Documented defect injection rates for the 1,200 base Kenyan SME orders.
DEFECT_RATES: dict[str, float] = {
    "name_casing_whitespace": 0.25,
    "name_title_prefix": 0.08,
    "phone_format_variant": 0.65,
    "phone_invalid": 0.025,
    "email_casing_whitespace": 0.20,
    "email_invalid": 0.025,
    "county_variant": 0.30,
    "product_category_variant": 0.25,
    "payment_method_variant": 0.35,
    "delivery_status_variant": 0.20,
    "amount_format_variant": 0.50,
    "amount_impossible": 0.008,
    "amount_outlier": 0.007,
    "quantity_float_or_word": 0.14,
    "quantity_impossible": 0.008,
    "date_format_variant": 0.60,
    "date_impossible": 0.005,
    "date_future": 0.005,
    "age_unit_or_word": 0.15,
    "age_impossible": 0.008,
    "disguised_missing_cell_rate": 0.025,
    "real_nan_email": 0.08,
    "real_nan_customer_age": 0.06,
    "real_nan_county": 0.03,
    "real_nan_amount_kes": 0.025,
    "real_nan_notes": 0.25,
    "exact_duplicates": 0.02,
    "near_duplicates": 0.02,
}

RAW_ORDERS_HEADERS: dict[str, str] = {
    "order_id": "Order ID",
    "customer_name": "Customer Name ",
    "phone": "PHONE",
    "email": "Email",
    "county": "County",
    "product_category": "Product Category",
    "product": "Product",
    "quantity": "Quantity",
    "amount_kes": "Amount (KES)",
    "order_date": "Order Date",
    "payment_method": "Payment Method",
    "delivery_status": "Delivery Status",
    "customer_age": "Customer Age",
    "notes": "Notes",
}

DISGUISED_TOKENS: list[str] = [
    "",
    " ",
    "N/A",
    "n/a",
    "NA",
    "null",
    "None",
    "-",
    "--",
    "?",
    "unknown",
    "Not provided",
]

FIRST_NAMES: list[str] = [
    "John", "Mary", "Peter", "Grace", "David", "Faith", "Brian", "Esther",
    "Samuel", "Mercy", "Daniel", "Beatrice", "Kevin", "Lucy", "Joseph", "Ann",
    "Dennis", "Catherine", "Victor", "Alice", "George", "Sarah", "Kelvin", "Joyce",
]

LAST_NAMES: list[str] = [
    "Kamau", "Wanjiku", "Otieno", "Achieng", "Mwangi", "Njoroge", "Ochieng",
    "Wambui", "Kiprop", "Chebet", "Mutua", "Muthoni", "Omondi", "Kariuki",
    "Naliaka", "Barasa", "Kiplagat", "Wairimu", "Onyango", "Nyambura",
]

COUNTIES: list[str] = [
    "Nairobi", "Mombasa", "Kisumu", "Nakuru", "Kiambu",
    "Uasin Gishu", "Machakos", "Nyeri", "Meru", "Kilifi",
]

PRODUCTS_BY_CATEGORY: dict[str, list[tuple[str, int]]] = {
    "Electronics": [
        ("USB-C Power Bank", 2800),
        ("Wireless Earbuds", 3500),
        ("LED Desk Lamp", 1900),
        ("Bluetooth Speaker", 4200),
    ],
    "Groceries": [
        ("Cooking Oil 2L", 650),
        ("Maize Flour 2kg", 220),
        ("Kenyan Tea Pack", 450),
        ("Basmati Rice 5kg", 1100),
    ],
    "Clothing": [
        ("Cotton Polo Shirt", 1400),
        ("Canvas Sneakers", 3200),
        ("Denim Jacket", 4500),
        ("School Sweater", 1200),
    ],
    "Home & Kitchen": [
        ("Electric Kettle", 2400),
        ("Non-Stick Pan", 1800),
        ("Flask 1.5L", 1350),
        ("Storage Container Set", 1600),
    ],
    "Beauty & Personal Care": [
        ("Shea Body Lotion", 850),
        ("Herbal Shampoo", 700),
        ("Sunscreen Gel", 1500),
        ("Beard Grooming Kit", 2100),
    ],
    "Stationery": [
        ("A4 Exercise Book Pack", 600),
        ("Gel Pen Box", 480),
        ("Scientific Calculator", 1750),
        ("Hardcover Ledger", 950),
    ],
}

PAYMENT_METHODS: list[str] = ["M-Pesa", "Cash", "Bank Transfer", "Card"]
DELIVERY_STATUSES: list[str] = ["Delivered", "Pending", "In Transit", "Cancelled", "Returned"]
CLEAN_NOTES: list[str] = [
    "Call on arrival",
    "Leave at reception",
    "Deliver before noon",
    "Customer prefers SMS",
    "Fragile item",
    "Repeat buyer",
]


def _int_to_word(n: int) -> str:
    """Convert small integers 1..99 into English words for test defect injection."""
    ones = [
        "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
        "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
        "seventeen", "eighteen", "nineteen",
    ]
    tens = {20: "twenty", 30: "thirty", 40: "forty", 50: "fifty", 60: "sixty", 70: "seventy"}
    if n < 20:
        return ones[n]
    t, r = divmod(n, 10)
    return tens[t * 10] if r == 0 else f"{tens[t * 10]}-{ones[r]}"


def _format_phone_variant(clean_phone: str, rng: np.random.Generator) -> str:
    """Render a clean +2547XXXXXXXX / +2541XXXXXXXX phone into a messy format."""
    local9 = clean_phone[4:]  # 7XXXXXXXX or 1XXXXXXXX
    choice = int(rng.integers(0, 5))
    if choice == 0:
        return f"0{local9}"
    if choice == 1:
        return local9
    if choice == 2:
        return f"254{local9}"
    if choice == 3:
        return f"0{local9[:3]} {local9[3:6]} {local9[6:]}"
    return f"0{local9[:3]}-{local9[3:6]}-{local9[6:]}"


def _format_amount_variant(amount: float, rng: np.random.Generator) -> str:
    """Render a numeric KES amount into a messy currency string."""
    val = int(round(amount))
    choice = int(rng.integers(0, 5))
    if choice == 0:
        return f"KES {val:,}"
    if choice == 1:
        return f"Ksh{val}"
    if choice == 2:
        return f"{val:,.2f}"
    if choice == 3:
        return f"{val}/="
    return f"{val / 1000:.1f}k" if val % 100 == 0 else f"KES {val}"


def _format_date_variant(iso_date: str, rng: np.random.Generator) -> str:
    """Render an ISO YYYY-MM-DD date string into mixed Kenyan/US date formats."""
    ts = pd.Timestamp(iso_date)
    formats = [
        "%d/%m/%Y",
        "%d-%m-%Y",
        "%d %b %Y",
        "%B %d, %Y",
    ]
    # Include unambiguous US-style MM/DD/YYYY only when day > 12.
    if ts.day > 12:
        formats.append("%m/%d/%Y")
    fmt = str(rng.choice(formats))
    return ts.strftime(fmt)


def generate_orders_dataset(
    seed: int = 42,
    n_orders: int = 1200,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Generate clean ground-truth orders and a deliberately messy raw DataFrame.

    Args:
        seed: Random seed for reproducible generation.
        n_orders: Number of unique base orders before duplicate injection.

    Returns:
        Tuple of (messy_orders_df, ground_truth_clean_df, defects_injected_dict).
    """
    rng = np.random.default_rng(seed)

    categories = list(PRODUCTS_BY_CATEGORY.keys())
    base_dates = pd.date_range("2024-01-05", "2026-10-30", freq="D")

    records: list[dict[str, Any]] = []
    for idx in range(1, n_orders + 1):
        first = str(rng.choice(FIRST_NAMES))
        last = str(rng.choice(LAST_NAMES))
        name = f"{first} {last}"
        prefix = str(rng.choice(["7", "1"], p=[0.85, 0.15]))
        suffix = "".join(str(d) for d in rng.integers(0, 10, size=8))
        phone = f"+254{prefix}{suffix}"
        domain = str(rng.choice(["example.com", "shopmail.ke", "gmail.com"], p=[0.35, 0.35, 0.30]))
        email = f"{first.lower()}.{last.lower()}{idx % 97}@{domain}"

        county = str(rng.choice(COUNTIES, p=[0.32, 0.15, 0.10, 0.10, 0.10, 0.06, 0.05, 0.04, 0.04, 0.04]))
        cat = str(rng.choice(categories))
        prod_list = PRODUCTS_BY_CATEGORY[cat]
        prod_name, unit_price = prod_list[int(rng.integers(0, len(prod_list)))]
        qty = int(rng.integers(1, 6))
        amount = float(unit_price * qty)
        order_date = pd.Timestamp(rng.choice(base_dates)).strftime("%Y-%m-%d")
        payment = str(rng.choice(PAYMENT_METHODS, p=[0.58, 0.20, 0.14, 0.08]))
        status = str(rng.choice(DELIVERY_STATUSES, p=[0.65, 0.12, 0.13, 0.06, 0.04]))
        age = int(rng.integers(19, 68))
        note = str(rng.choice(CLEAN_NOTES))

        records.append(
            {
                "order_id": f"ORD-{idx:04d}",
                "customer_name": name,
                "phone": phone,
                "email": email,
                "county": county,
                "product_category": cat,
                "product": prod_name,
                "quantity": qty,
                "amount_kes": amount,
                "order_date": order_date,
                "payment_method": payment,
                "delivery_status": status,
                "customer_age": age,
                "notes": note,
            }
        )

    ground_truth = pd.DataFrame(records)

    # Inject plausible-but-extreme outlier amounts BEFORE copying ground truth
    # so these valid high-value bulk orders remain in ground truth and get flagged, not deleted.
    n_outliers = max(5, round(n_orders * DEFECT_RATES["amount_outlier"]))
    outlier_idx = rng.choice(n_orders, size=n_outliers, replace=False)
    for i in outlier_idx:
        ground_truth.at[int(i), "product_category"] = "Electronics"
        ground_truth.at[int(i), "product"] = "Commercial Printer Bundle"
        ground_truth.at[int(i), "quantity"] = int(rng.integers(2, 5))
        ground_truth.at[int(i), "amount_kes"] = float(rng.integers(55000, 95000))

    # Work on an object DataFrame so mixed string/numeric messy values store cleanly.
    messy = ground_truth.astype(object).copy()
    counts: dict[str, int] = {}

    def _pick_disjoint(n: int, exclude: set[int] | None = None) -> list[int]:
        pool = np.array([i for i in range(n_orders) if not exclude or i not in exclude])
        take = min(n, len(pool))
        return [int(x) for x in rng.choice(pool, size=take, replace=False)]

    # 1. Customer Name: title prefixes + casing/whitespace defects
    name_prefix_idx = _pick_disjoint(round(n_orders * DEFECT_RATES["name_title_prefix"]))
    for i in name_prefix_idx:
        title = str(rng.choice(["Mr.", "Mrs.", "Ms.", "Dr."]))
        messy.at[i, "customer_name"] = f"{title} {messy.at[i, 'customer_name']}"
    counts["name_title_prefix"] = len(name_prefix_idx)

    name_ws_idx = _pick_disjoint(round(n_orders * DEFECT_RATES["name_casing_whitespace"]))
    for i in name_ws_idx:
        parts = str(messy.at[i, "customer_name"]).split()
        if len(parts) >= 2:
            variant = f"  {parts[0].upper()}   {' '.join(p.lower() for p in parts[1:])} "
        else:
            variant = f"  {parts[0].lower()}  "
        messy.at[i, "customer_name"] = variant
    counts["name_casing_whitespace"] = len(name_ws_idx)

    # 2. Phones: format variants and invalid phones
    phone_invalid_idx = _pick_disjoint(round(n_orders * DEFECT_RATES["phone_invalid"]))
    bad_phones = ["07123456789", "0712", "020-2345678", "020 445566", "0800123456"]
    for i in phone_invalid_idx:
        messy.at[i, "phone"] = str(rng.choice(bad_phones))
    counts["phone_invalid"] = len(phone_invalid_idx)

    phone_var_idx = _pick_disjoint(
        round(n_orders * DEFECT_RATES["phone_format_variant"]), set(phone_invalid_idx)
    )
    for i in phone_var_idx:
        messy.at[i, "phone"] = _format_phone_variant(str(messy.at[i, "phone"]), rng)
    counts["phone_format_variant"] = len(phone_var_idx)

    # 3. Emails: invalid typos, casing/whitespace, real NaNs
    email_nan_idx = _pick_disjoint(round(n_orders * DEFECT_RATES["real_nan_email"]))
    for i in email_nan_idx:
        messy.at[i, "email"] = np.nan
    counts["real_nan_email"] = len(email_nan_idx)

    email_bad_idx = _pick_disjoint(
        round(n_orders * DEFECT_RATES["email_invalid"]), set(email_nan_idx)
    )
    for i in email_bad_idx:
        orig = str(messy.at[i, "email"])
        if rng.random() < 0.5:
            messy.at[i, "email"] = orig.replace("@", "")
        else:
            messy.at[i, "email"] = orig.replace(".com", ",com").replace(".ke", ",ke")
    counts["email_invalid"] = len(email_bad_idx)

    email_ws_idx = _pick_disjoint(
        round(n_orders * DEFECT_RATES["email_casing_whitespace"]),
        set(email_nan_idx) | set(email_bad_idx),
    )
    for i in email_ws_idx:
        messy.at[i, "email"] = f"  {str(messy.at[i, 'email']).upper()} "
    counts["email_casing_whitespace"] = len(email_ws_idx)

    # 4. Counties: real NaNs + typos/aliases
    county_nan_idx = _pick_disjoint(round(n_orders * DEFECT_RATES["real_nan_county"]))
    for i in county_nan_idx:
        messy.at[i, "county"] = np.nan
    counts["real_nan_county"] = len(county_nan_idx)

    county_variants: dict[str, list[str]] = {
        "Nairobi": ["nairobi", "NAIROBI ", "Nbi", "Nairobi County"],
        "Mombasa": ["Mombassa", "mombasa", "Mombasa County", "MSA"],
        "Kisumu": ["kisumu", "KISUMU ", "Kisumu County"],
        "Nakuru": ["Nakuru Cnty", "nakuru", "Nakuru County"],
        "Kiambu": ["Kiambu County", "kiambu", "Kiambu Cnty"],
        "Uasin Gishu": ["uasin gishu", "Eldoret", "Uasin-Gishu"],
        "Machakos": ["machakos", "Machakoss"],
        "Nyeri": ["nyeri", "NYERI "],
        "Meru": ["meru", "MERU "],
        "Kilifi": ["kilifi", "Killifi"],
    }
    county_var_idx = _pick_disjoint(
        round(n_orders * DEFECT_RATES["county_variant"]), set(county_nan_idx)
    )
    for i in county_var_idx:
        c = str(messy.at[i, "county"])
        messy.at[i, "county"] = str(rng.choice(county_variants[c]))
    counts["county_variant"] = len(county_var_idx)

    # 5. Product category, payment method, delivery status variants
    cat_variants: dict[str, list[str]] = {
        "Electronics": ["electronics", "ELEC", "Electronic"],
        "Groceries": ["groceries ", "grocery", "GROCERIES"],
        "Clothing": ["clothing", "clothes", "Clothng"],
        "Home & Kitchen": ["Home and Kitchen", "home & kitchen", "Home/Kitchen"],
        "Beauty & Personal Care": ["beauty & personal care", "Beauty", "Personal Care"],
        "Stationery": ["stationery", "Stationary", "STATIONERY"],
    }
    cat_var_idx = _pick_disjoint(round(n_orders * DEFECT_RATES["product_category_variant"]))
    for i in cat_var_idx:
        c = str(messy.at[i, "product_category"])
        messy.at[i, "product_category"] = str(rng.choice(cat_variants[c]))
    counts["product_category_variant"] = len(cat_var_idx)

    pay_variants: dict[str, list[str]] = {
        "M-Pesa": ["mpesa", "M PESA", "Mpesa", "m-pesa"],
        "Cash": ["cash", "CASH", "Cash "],
        "Bank Transfer": ["Bank transfer", "bank transfer", "BANK TRANSFER", "EFT"],
        "Card": ["card", "CARD", "Credit Card"],
    }
    pay_var_idx = _pick_disjoint(round(n_orders * DEFECT_RATES["payment_method_variant"]))
    for i in pay_var_idx:
        p = str(messy.at[i, "payment_method"])
        messy.at[i, "payment_method"] = str(rng.choice(pay_variants[p]))
    counts["payment_method_variant"] = len(pay_var_idx)

    status_variants: dict[str, list[str]] = {
        "Delivered": ["delivered", "DELIVERED ", "Complete"],
        "Pending": ["pending", "pendng", "PENDING"],
        "In Transit": ["In-Transit", "in transit", "Transit"],
        "Cancelled": ["cancelled", "canceled", "CANCELLED"],
        "Returned": ["returned", "RETURNED"],
    }
    status_var_idx = _pick_disjoint(round(n_orders * DEFECT_RATES["delivery_status_variant"]))
    for i in status_var_idx:
        s = str(messy.at[i, "delivery_status"])
        messy.at[i, "delivery_status"] = str(rng.choice(status_variants[s]))
    counts["delivery_status_variant"] = len(status_var_idx)

    # 6. Amounts: real NaNs, impossible values, format variants (outliers tracked separately)
    counts["amount_outlier"] = len(outlier_idx)
    amt_nan_idx = _pick_disjoint(
        round(n_orders * DEFECT_RATES["real_nan_amount_kes"]), set(int(x) for x in outlier_idx)
    )
    for i in amt_nan_idx:
        messy.at[i, "amount_kes"] = np.nan
    counts["real_nan_amount_kes"] = len(amt_nan_idx)

    amt_imp_idx = _pick_disjoint(
        round(n_orders * DEFECT_RATES["amount_impossible"]),
        set(int(x) for x in outlier_idx) | set(amt_nan_idx),
    )
    for i in amt_imp_idx:
        messy.at[i, "amount_kes"] = str(rng.choice(["-500", "-1200", "0", "99999999"]))
    counts["amount_impossible"] = len(amt_imp_idx)

    amt_fmt_idx = _pick_disjoint(
        round(n_orders * DEFECT_RATES["amount_format_variant"]),
        set(amt_nan_idx) | set(amt_imp_idx),
    )
    for i in amt_fmt_idx:
        messy.at[i, "amount_kes"] = _format_amount_variant(float(messy.at[i, "amount_kes"]), rng)
    counts["amount_format_variant"] = len(amt_fmt_idx)

    # 7. Quantities: impossible (0 / negative), float strings ("2.0"), words ("two")
    qty_imp_idx = _pick_disjoint(round(n_orders * DEFECT_RATES["quantity_impossible"]))
    for i in qty_imp_idx:
        messy.at[i, "quantity"] = int(rng.choice([0, -1, -3]))
    counts["quantity_impossible"] = len(qty_imp_idx)

    qty_var_idx = _pick_disjoint(
        round(n_orders * DEFECT_RATES["quantity_float_or_word"]), set(qty_imp_idx)
    )
    for i in qty_var_idx:
        q = int(messy.at[i, "quantity"])
        messy.at[i, "quantity"] = f"{q}.0" if rng.random() < 0.55 else _int_to_word(q)
    counts["quantity_float_or_word"] = len(qty_var_idx)

    # 8. Order Dates: impossible dates, future dates, mixed date formats
    date_imp_idx = _pick_disjoint(round(n_orders * DEFECT_RATES["date_impossible"]))
    for i in date_imp_idx:
        messy.at[i, "order_date"] = str(rng.choice(["31/02/2025", "30/02/2025"]))
    counts["date_impossible"] = len(date_imp_idx)

    date_fut_idx = _pick_disjoint(
        round(n_orders * DEFECT_RATES["date_future"]), set(date_imp_idx)
    )
    for i in date_fut_idx:
        messy.at[i, "order_date"] = str(rng.choice(["2028-05-14", "2029-01-20"]))
    counts["date_future"] = len(date_fut_idx)

    date_var_idx = _pick_disjoint(
        round(n_orders * DEFECT_RATES["date_format_variant"]),
        set(date_imp_idx) | set(date_fut_idx),
    )
    for i in date_var_idx:
        messy.at[i, "order_date"] = _format_date_variant(str(messy.at[i, "order_date"]), rng)
    counts["date_format_variant"] = len(date_var_idx)

    # 9. Customer Age: real NaNs, impossible ages (-5, 0, 150), "25 yrs", "twenty-five"
    age_nan_idx = _pick_disjoint(round(n_orders * DEFECT_RATES["real_nan_customer_age"]))
    for i in age_nan_idx:
        messy.at[i, "customer_age"] = np.nan
    counts["real_nan_customer_age"] = len(age_nan_idx)

    age_imp_idx = _pick_disjoint(
        round(n_orders * DEFECT_RATES["age_impossible"]), set(age_nan_idx)
    )
    for i in age_imp_idx:
        messy.at[i, "customer_age"] = int(rng.choice([-5, 0, 150]))
    counts["age_impossible"] = len(age_imp_idx)

    age_var_idx = _pick_disjoint(
        round(n_orders * DEFECT_RATES["age_unit_or_word"]),
        set(age_nan_idx) | set(age_imp_idx),
    )
    for i in age_var_idx:
        a = int(messy.at[i, "customer_age"])
        messy.at[i, "customer_age"] = f"{a} yrs" if rng.random() < 0.65 else _int_to_word(a)
    counts["age_unit_or_word"] = len(age_var_idx)

    # 10. Notes: real NaNs
    notes_nan_idx = _pick_disjoint(round(n_orders * DEFECT_RATES["real_nan_notes"]))
    for i in notes_nan_idx:
        messy.at[i, "notes"] = np.nan
    counts["real_nan_notes"] = len(notes_nan_idx)

    # 11. Scatter disguised missing tokens across optional/semi-optional columns
    # Exclude cells that already received an impossible/invalid defect so counts stay exact.
    protected_by_col: dict[str, set[int]] = {
        "email": set(email_nan_idx) | set(email_bad_idx) | set(email_ws_idx),
        "county": set(county_nan_idx) | set(county_var_idx),
        "payment_method": set(pay_var_idx),
        "delivery_status": set(status_var_idx),
        "customer_age": set(age_nan_idx) | set(age_imp_idx) | set(age_var_idx),
        "notes": set(notes_nan_idx),
    }
    disguised_cols = ["email", "county", "payment_method", "delivery_status", "customer_age", "notes"]
    disguised_count = 0
    for col in disguised_cols:
        n_disg = round(n_orders * DEFECT_RATES["disguised_missing_cell_rate"])
        excluded = protected_by_col.get(col, set())
        eligible_indices = [
            i for i in range(n_orders) if i not in excluded and pd.notna(messy.at[i, col])
        ]
        if eligible_indices:
            chosen = rng.choice(
                eligible_indices, size=min(n_disg, len(eligible_indices)), replace=False
            )
            for idx in chosen:
                messy.at[int(idx), col] = str(rng.choice(DISGUISED_TOKENS))
                disguised_count += 1
    counts["disguised_missing_tokens"] = disguised_count

    # Track order_id casing/whitespace variants slightly (still cleanable by id cleaner)
    id_ws_idx = _pick_disjoint(25)
    for i in id_ws_idx:
        messy.at[i, "order_id"] = f" {str(messy.at[i, 'order_id']).lower()} "
    counts["order_id_casing_whitespace"] = len(id_ws_idx)

    # 12. Exact duplicate rows (copied verbatim from valid messy rows)
    clean_eligible = [
        i for i in range(n_orders)
        if i not in set(amt_imp_idx) | set(qty_imp_idx) | set(date_imp_idx) | set(date_fut_idx) | set(age_imp_idx)
    ]
    exact_dup_src = rng.choice(
        clean_eligible,
        size=round(n_orders * DEFECT_RATES["exact_duplicates"]),
        replace=False,
    )
    exact_dups = messy.iloc[exact_dup_src].copy()
    counts["exact_duplicates"] = len(exact_dups)

    # 13. Near-duplicate rows: same order after normalisation, differing in casing/whitespace/
    # phone format, with one copy strictly more complete (extra NaNs).
    remaining_eligible = [
        i for i in clean_eligible
        if i not in set(int(x) for x in exact_dup_src)
        and pd.notna(messy.at[i, "email"])
        and pd.notna(messy.at[i, "notes"])
    ]
    near_dup_src = rng.choice(
        remaining_eligible,
        size=min(round(n_orders * DEFECT_RATES["near_duplicates"]), len(remaining_eligible)),
        replace=False,
    )
    near_dup_rows: list[dict[str, Any]] = []
    for src_i in near_dup_src:
        gt_row = ground_truth.iloc[int(src_i)].to_dict()
        copy_row = messy.iloc[int(src_i)].to_dict()
        copy_row["order_id"] = f" {str(gt_row['order_id']).lower()} "
        copy_row["customer_name"] = f"  {str(gt_row['customer_name']).upper()} "
        copy_row["phone"] = _format_phone_variant(str(gt_row["phone"]), rng)
        # Drop 2 fields on the near-duplicate so the other copy is strictly more complete.
        copy_row["email"] = np.nan
        copy_row["notes"] = np.nan
        near_dup_rows.append(copy_row)
    near_dups = pd.DataFrame(near_dup_rows)
    counts["near_duplicates"] = len(near_dups)

    messy_full = pd.concat([messy, exact_dups, near_dups], ignore_index=True)
    # Shuffle rows deterministically so duplicates are scattered naturally.
    shuffle_order = rng.permutation(len(messy_full))
    messy_full = messy_full.iloc[shuffle_order].reset_index(drop=True)

    # Rename headers to intentionally messy raw headers.
    messy_full = messy_full.rename(columns=RAW_ORDERS_HEADERS)

    defects_payload: dict[str, Any] = {
        "seed": seed,
        "base_orders": n_orders,
        "total_raw_rows": len(messy_full),
        "documented_rates": DEFECT_RATES,
        "actual_counts": counts,
    }
    return messy_full, ground_truth, defects_payload


def generate_students_dataset(seed: int = 42, n_students: int = 60) -> pd.DataFrame:
    """Generate a smaller messy Kenyan college students dataset (~60 rows + duplicates).

    Uses columns: Student Name, Admission No, Course, Phone, Date of Birth, Fee Paid.
    """
    rng = np.random.default_rng(seed + 100)

    courses = [
        "Data Science",
        "Software Engineering",
        "Cybersecurity",
        "Business Analytics",
        "Cloud Computing",
    ]
    course_fees = {
        "Data Science": 65000,
        "Software Engineering": 60000,
        "Cybersecurity": 62000,
        "Business Analytics": 55000,
        "Cloud Computing": 58000,
    }
    course_variants = {
        "Data Science": ["data sci", "DS", "data science "],
        "Software Engineering": ["Softwre Eng", "SWE", "software engineering"],
        "Cybersecurity": ["Cyber Sec", "cyber security", "CYBERSECURITY"],
        "Business Analytics": ["bus analytics", "BA", "business analytics"],
        "Cloud Computing": ["cloud", "Cloud Computng", "CLOUD COMPUTING"],
    }

    dob_dates = pd.date_range("1997-01-10", "2006-11-20", freq="D")
    rows: list[dict[str, Any]] = []
    for idx in range(1, n_students + 1):
        first = str(rng.choice(FIRST_NAMES))
        last = str(rng.choice(LAST_NAMES))
        name = f"{first} {last}"
        if rng.random() < 0.20:
            name = f"{rng.choice(['Mr.', 'Ms.'])} {name.upper()} "
        elif rng.random() < 0.30:
            name = f"  {first.lower()}   {last.upper()} "

        adm = f"ADM-2025-{idx:03d}"
        if rng.random() < 0.30:
            adm = f" {adm.lower()} "

        course = str(rng.choice(courses))
        fee = float(course_fees[course] + int(rng.integers(-5000, 6000)))
        course_messy = str(rng.choice(course_variants[course])) if rng.random() < 0.45 else course

        prefix = str(rng.choice(["7", "1"], p=[0.85, 0.15]))
        suffix = "".join(str(d) for d in rng.integers(0, 10, size=8))
        clean_phone = f"+254{prefix}{suffix}"
        phone = _format_phone_variant(clean_phone, rng) if rng.random() < 0.70 else clean_phone

        dob_iso = pd.Timestamp(rng.choice(dob_dates)).strftime("%Y-%m-%d")
        dob = _format_date_variant(dob_iso, rng) if rng.random() < 0.65 else dob_iso

        fee_messy: Any = _format_amount_variant(fee, rng) if rng.random() < 0.60 else fee

        rows.append(
            {
                "Student Name": name,
                "Admission No": adm,
                "Course": course_messy,
                "Phone": phone,
                "Date of Birth": dob,
                "Fee Paid": fee_messy,
            }
        )

    df = pd.DataFrame(rows, dtype=object)

    # Inject a few targeted defects: invalid phones, missing/disguised values, impossible rows.
    df.at[2, "Phone"] = "0712"  # too short
    df.at[5, "Phone"] = "020-2211334"  # landline
    df.at[8, "Course"] = "N/A"
    df.at[11, "Course"] = np.nan
    df.at[14, "Fee Paid"] = "unknown"
    df.at[17, "Fee Paid"] = np.nan
    df.at[20, "Fee Paid"] = "KES -5,000"  # impossible negative fee -> quarantine
    df.at[23, "Date of Birth"] = "31/02/2003"  # impossible date -> quarantine
    df.at[26, "Date of Birth"] = "2030-05-01"  # future DOB -> quarantine
    df.at[29, "Fee Paid"] = "KES 145,000"  # plausible extreme scholarship/double-term outlier

    # Add 2 exact duplicates and 2 near-duplicates (with one copy less complete).
    exact_dups = df.iloc[[0, 1]].copy()
    near_1 = df.iloc[3].to_dict()
    near_1["Admission No"] = str(near_1["Admission No"]).strip().lower()
    near_1["Student Name"] = f"  {str(near_1['Student Name']).upper()} "
    near_1["Phone"] = np.nan  # less complete
    near_2 = df.iloc[4].to_dict()
    near_2["Admission No"] = f" {str(near_2['Admission No']).strip()} "
    near_2["Course"] = np.nan  # less complete
    near_dups = pd.DataFrame([near_1, near_2])

    full = pd.concat([df, exact_dups, near_dups], ignore_index=True)
    full = full.iloc[rng.permutation(len(full))].reset_index(drop=True)
    return full


def generate_all_datasets(
    seed: int = 42,
    data_dir: str | Path = "data",
) -> dict[str, Path]:
    """Generate and save all raw datasets, ground truth, and defect counts."""
    base = Path(data_dir)
    raw_dir = base / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    messy_orders, ground_truth, defects_payload = generate_orders_dataset(seed=seed)
    messy_students = generate_students_dataset(seed=seed)

    orders_path = raw_dir / "messy_orders.csv"
    students_path = raw_dir / "messy_students.csv"
    gt_path = base / "ground_truth_clean.csv"
    defects_path = base / "defects_injected.json"

    messy_orders.to_csv(orders_path, index=False, encoding="utf-8")
    messy_students.to_csv(students_path, index=False, encoding="utf-8")
    ground_truth.to_csv(gt_path, index=False, encoding="utf-8")
    defects_path.write_text(json.dumps(defects_payload, indent=2), encoding="utf-8")

    return {
        "messy_orders": orders_path,
        "messy_students": students_path,
        "ground_truth": gt_path,
        "defects_injected": defects_path,
    }


if __name__ == "__main__":
    paths = generate_all_datasets(seed=42)
    for label, path in paths.items():
        print(f"Generated {label}: {path}")
