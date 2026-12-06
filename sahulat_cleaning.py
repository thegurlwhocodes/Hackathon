"""
Sahulat Data Cleaning Project - FemHack 2026 (AI & Data Science, Basic)
Phase 4: cleaning functions for customers, payments and bookings.
(Charts, export, summary report and tests are added in later phases.)
"""

import re
import numpy as np
import pandas as pd


# --------------------------------------------------------------------
# 1. LOADING
# --------------------------------------------------------------------
def load_data(path):
    """Read a CSV file. Every column is read as text (dtype=str) so that
    nothing is changed silently. Returns None if the file cannot be read."""
    try:
        # keep_default_na=False -> blank cells stay as "" instead of NaN,
        # so we can see exactly what the file contains.
        return pd.read_csv(path, dtype=str, keep_default_na=False)
    except FileNotFoundError:
        print(f"ERROR: file not found -> {path}")
    except pd.errors.EmptyDataError:
        print(f"ERROR: file is empty -> {path}")
    except Exception as error:
        print(f"ERROR: could not read {path}: {error}")
    return None


# --------------------------------------------------------------------
# 2. SMALL HELPERS
# --------------------------------------------------------------------
def detect_duplicates(df):
    """Count rows that are exact copies of an earlier row."""
    # duplicated() marks the 2nd, 3rd... copy as True; sum() counts the Trues
    return int(df.duplicated().sum())


def handle_missing_values(df, columns):
    """Turn blank text ("" or spaces) into real missing values (NaN) in the
    given columns. We do NOT fill them with made-up values."""
    for col in columns:
        # str.strip() removes spaces; replace('') -> NaN marks blanks as missing
        df[col] = df[col].str.strip().replace("", np.nan)
    return df


def make_key(text):
    """Lower-case a text and keep letters only, so that
    'Gulshan e Iqbal', 'GULSHAN-E-IQBAL' and ' gulshan-e-iqbal ' match."""
    return re.sub(r"[^a-z]", "", str(text).lower())


def clean_area_names(df, valid_areas):
    """Map every messy area spelling to one official name.
    Spellings we cannot match are left as NaN (never guessed)."""
    lookup = {make_key(name): name for name in valid_areas}
    df["area"] = df["area"].map(lambda value: lookup.get(make_key(value)))
    return df


def standardize_dates(series, formats):
    """Convert a text column to real dates. We try each known format in turn,
    so day/month is never guessed. Values matching no format become NaT."""
    result = pd.Series(pd.NaT, index=series.index, dtype="datetime64[ns]")
    for fmt in formats:
        parsed = pd.to_datetime(series, format=fmt, errors="coerce")
        # fillna keeps what is already parsed and fills only the gaps
        result = result.fillna(parsed)
    return result


def text_to_number(series):
    """'1570 PKR' -> 1570.0 ; anything unreadable -> NaN."""
    cleaned = series.str.replace(r"[^0-9.\-]", "", regex=True)
    return pd.to_numeric(cleaned, errors="coerce")


# --------------------------------------------------------------------
# 3. CLEANING EACH DATASET (every function works on a COPY)
# --------------------------------------------------------------------
def clean_customers(raw, valid_areas):
    df = raw.copy()
    log = {}
    # remove stray spaces from every text column first
    for col in df.columns:
        df[col] = df[col].str.strip()

    # (a) area names -- done BEFORE duplicates so 'Malir'/'MALIR' collapse
    df = clean_area_names(df, valid_areas)
    log["area_unmatched_after_cleaning"] = int(df["area"].isna().sum())

    # (b) city: 'KHI' is an abbreviation of Karachi
    log["city_KHI_fixed"] = int((df["city"] == "KHI").sum())
    df["city"] = df["city"].replace({"KHI": "Karachi"})

    # (c) blank emails -> real missing values (rows are kept)
    df = handle_missing_values(df, ["email"])

    # (d) signup_date -> real date
    df["signup_date"] = standardize_dates(df["signup_date"], ["%Y-%m-%d"])

    # (e) duplicates last
    log["duplicates_removed"] = detect_duplicates(df)
    df = df.drop_duplicates().reset_index(drop=True)
    return df, log


def clean_payments(raw):
    df = raw.copy()
    log = {}
    for col in df.columns:
        df[col] = df[col].str.strip()

    # (a) payment method spelling: compare letters only, lowercase
    official = ["Raast", "JazzCash", "Easypaisa", "Card",
                "Sahulat Wallet", "Cash on Service"]
    lookup = {make_key(name): name for name in official}
    fixed = df["method"].map(lambda v: lookup.get(make_key(v)))
    log["method_fixed"] = int((fixed != df["method"]).sum())
    df["method"] = fixed

    # (b) text amounts ('1570 PKR') -> numbers
    log["text_amounts_converted"] = int(
        df["amount_pkr"].str.contains("[A-Za-z]", regex=True).sum())
    df["amount_pkr"] = text_to_number(df["amount_pkr"])
    log["amount_unreadable"] = int(df["amount_pkr"].isna().sum())

    # (c) date and fraud flag types
    df["paid_at"] = standardize_dates(df["paid_at"], ["%Y-%m-%d %H:%M:%S"])
    df["is_flagged_fraud"] = pd.to_numeric(df["is_flagged_fraud"],
                                           errors="coerce").astype("Int64")

    # (d) duplicates
    log["duplicates_removed"] = detect_duplicates(df)
    df = df.drop_duplicates().reset_index(drop=True)
    return df, log


def clean_bookings(raw, clean_pay, clean_cust, services):
    df = raw.copy()
    log = {}
    for col in df.columns:
        df[col] = df[col].str.strip()

    # (a) duplicates
    log["duplicates_removed"] = detect_duplicates(df)
    df = df.drop_duplicates().reset_index(drop=True)

    # (b) mixed date formats
    df["booked_at"] = standardize_dates(
        df["booked_at"], ["%Y-%m-%d %H:%M:%S", "%d/%m/%Y %H:%M"])
    df["scheduled_for"] = standardize_dates(df["scheduled_for"], ["%Y-%m-%d"])
    log["booked_at_unparsed"] = int(df["booked_at"].isna().sum())

    # (c) status: lower-case -> official spelling
    official = ["Completed", "Pending", "In Progress", "Cancelled", "No-show"]
    lookup = {make_key(s): s for s in official}
    fixed = df["status"].map(lambda v: lookup.get(make_key(v)))
    log["status_fixed"] = int((fixed != df["status"]).sum())
    df["status"] = fixed

    # (d) prices: placeholders (-1, 9999999, blank) are invalid -> NaN
    price = pd.to_numeric(df["quoted_price_pkr"], errors="coerce")
    invalid = price.isna() | (price <= 0) | (price == 9999999)
    log["invalid_prices_before"] = int(invalid.sum())
    price = price.mask(invalid)              # mask() sets invalid ones to NaN
    df["price_source"] = np.where(invalid, "missing", "original")

    # (e) recover a bad price from the payment, but never from a
    #     fraud-flagged payment (fraud amounts are inflated)
    ok_pay = clean_pay[(clean_pay["is_flagged_fraud"] == 0)
                       & clean_pay["amount_pkr"].notna()]
    pay_amount = df["booking_id"].map(
        ok_pay.set_index("booking_id")["amount_pkr"])
    can_recover = invalid & pay_amount.notna()
    price = price.where(~can_recover, pay_amount)
    df.loc[can_recover, "price_source"] = "from_payment"
    df["quoted_price_pkr"] = price
    log["prices_recovered_from_payment"] = int(can_recover.sum())
    log["prices_still_missing"] = int(price.isna().sum())

    # (f) sanity check on recovered prices: inside the service range?
    rng = services.set_index("service_id")
    low = df["service_id"].map(pd.to_numeric(rng["min_price_pkr"]))
    high = df["service_id"].map(pd.to_numeric(rng["max_price_pkr"]))
    outside = (price < low) | (price > high)
    log["prices_outside_service_range"] = int(outside.sum())

    # (g) orphan customers: keep the row, add a flag
    df["customer_found"] = df["customer_id"].isin(clean_cust["customer_id"])
    log["orphan_booking_rows"] = int((~df["customer_found"]).sum())
    return df, log


# --------------------------------------------------------------------
# Temporary runner for Phase 4 (the full main() comes later)
# --------------------------------------------------------------------
if __name__ == "__main__":
    cust_raw = load_data("data/customers_messy.csv")
    pay_raw = load_data("data/payments_messy.csv")
    book_raw = load_data("data/bookings_messy.csv")
    services = load_data("data/services.csv")

    if any(x is None for x in (cust_raw, pay_raw, book_raw, services)):
        raise SystemExit("A file could not be loaded - stopping.")

    # official area names come from the bookings file (already clean)
    valid_areas = sorted(book_raw["area"].str.strip().unique())

    cust, log_c = clean_customers(cust_raw, valid_areas)
    pay, log_p = clean_payments(pay_raw)
    book, log_b = clean_bookings(book_raw, pay, cust, services)

    for name, log, before, after in [("CUSTOMERS", log_c, cust_raw, cust),
                                     ("PAYMENTS", log_p, pay_raw, pay),
                                     ("BOOKINGS", log_b, book_raw, book)]:
        print(f"\n== {name}: {len(before)} -> {len(after)} rows ==")
        for key, value in log.items():
            print(f"  {key}: {value}")
