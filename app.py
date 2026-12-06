
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import font_manager
import seaborn as sns
import streamlit as st

# Payment methods ke official naam
official_methods= ["Raast", "JazzCash", "Easypaisa", "Card",
                    "Sahulat Wallet", "Cash on Service"]

# Booking status ke official naam
official_stauses= ["Completed", "Pending", "In Progress", "Cancelled",
                     "No-show"]

# font ki list: pehle Aptos, agr aptos na mile to maine uske alterrrnativefont
font_stack= ["Aptos", "Segoe UI", "Calibri", "Arial", "DejaVu Sans"]

# Charts ke colours (navy aur blue shades)
navy,blue,grey = "#1F3A5F", "#4A78A8", "#8FA3B8"


def load_data(path):
# CSV file padhta hai (path ya upload ki hui file).
# Har column ko text (str) ki tarah use krne ke liyee hain taake kuch bhii change na ho ske, if we cant found file then yeh none return karega
# try maine error handling ke liyee use kiya hai
    try:
        # keep_default_na=False: khali cell khali hi rahega, NaN nahi banega
        return pd.read_csv(path, dtype=str, keep_default_na=False)
    except FileNotFoundError:
        print(f"ERROR: File not Found. {path}")
    except pd.errors.EmptyDataError:
        print(f"ERROR: File is empty. {path}")
    except Exception as error:
        print(f"ERROR: {path} can't read: {error}")
    return None


def detect_duplicates(df):
# duplicated rows ka sum
    return int(df.duplicated().sum())

def handle_missing_values(df, columns):
#Khali text ("" ya sirf spaces) ko asli missing value NaN banjayengii
    for col in columns:
        df[col] = df[col].str.strip().replace("", np.nan)
    return df
def make_key(text):
# uppercase and lower but name same hai isme usko handle kiya hai
    return "".join(ch for ch in str(text).lower() if ch.isalpha())

def clean_area_names(df, valid_areas):
#Har galat spelling ko official area naam mein change krdiya
#Jo spelling match na ho use NaN rakhdi
# dictionary: key official naam, justlike'dha' 'DHA'
    lookup = {make_key(name): name for name in valid_areas}
    df["area"] = df["area"].map(lambda value: lookup.get(make_key(value)))
    return df

def standardize_dates(series, formats):
#Text column ko asli date mein change kiya hai
# har known format aik aik krke try honge
    result = pd.Series(pd.NaT, index=series.index, dtype="datetime64[ns]")
    for fmt in formats:
        # errors="coerce": galat value par crash nahi, NaT ban jata hai
        parsed = pd.to_datetime(series, format=fmt, errors="coerce")
        # fillna: jo pehle parse ho chuka use rakho, sirf khali jagah bharo
        result = result.fillna(parsed)
    return result

def text_to_number(series):

# sirf digits,point or min rakhi
    cleaned = series.str.replace(r"[^0-9.\-]", "", regex=True)
    return pd.to_numeric(cleaned, errors="coerce")


def clean_customers(raw, valid_areas):
    df = raw.copy()          # copy file isliyee banayii hai take original data change nhi ho
    log = {}

    #all texts ke columns ke aage peechee ki spacess remove
    for col in df.columns:
        df[col] = df[col].str.strip()

    #duplicates handle
    df = clean_area_names(df, valid_areas)
    log["area_unmatched_after_cleaning"] = int(df["area"].isna().sum())

    #'KHI' Karachi ka short form hai
    log["city_KHI_fixed"] = int((df["city"] == "KHI").sum())
    df["city"] = df["city"].replace({"KHI": "Karachi"})

    #jinki emails nhi hain unko missing values krdiya
    df = handle_missing_values(df, ["email"])

    #signup date k real date mai convert
    df["signup_date"] = standardize_dates(df["signup_date"], ["%Y-%m-%d"])

    # (e) Duplicates sab se aakhir mein
    log["duplicates_removed"] = detect_duplicates(df)
    df = df.drop_duplicates().reset_index(drop=True)
    return df, log

def clean_payments(raw):
    df = raw.copy()
    log = {}
    for col in df.columns:
        df[col] = df[col].str.strip()

    #spelling change
    lookup = {make_key(name): name for name in official_methods}
    fixed = df["method"].map(lambda value: lookup.get(make_key(value)))
    log["method_fixed"] = int((fixed != df["method"]).sum())
    df["method"] = fixed

    # amount jo number mai honi chhyeh unko text se number mai means string se integer mai convert krdiya
    log["text_amounts_converted"] = int(
        df["amount_pkr"].str.contains("[A-Za-z]", regex=True).sum())
    df["amount_pkr"] = text_to_number(df["amount_pkr"])
    log["amount_unreadable"] = int(df["amount_pkr"].isna().sum())

    # date or fraud means red flags ko handle
    df["paid_at"] = standardize_dates(df["paid_at"], ["%Y-%m-%d %H:%M:%S"])
    df["is_flagged_fraud"] = pd.to_numeric(
        df["is_flagged_fraud"], errors="coerce").astype("Int64")

    # duplicates
    log["duplicates_removed"] = detect_duplicates(df)
    df = df.drop_duplicates().reset_index(drop=True)
    return df, log

def clean_bookings(raw, clean_pay, clean_cust, services=None):
    df = raw.copy()
    log = {}
    for col in df.columns:
        df[col] = df[col].str.strip()

    #Duplicates
    log["duplicates_removed"] = detect_duplicates(df)
    df = df.drop_duplicates().reset_index(drop=True)

    #Mixed date formats handling
    df["booked_at"] = standardize_dates(
        df["booked_at"], ["%Y-%m-%d %H:%M:%S", "%d/%m/%Y %H:%M"])
    df["scheduled_for"] = standardize_dates(df["scheduled_for"], ["%Y-%m-%d"])
    log["booked_at_unparsed"] = int(df["booked_at"].isna().sum())

    #'completed' ko samne format mai likna hai
    lookup = {make_key(s): s for s in official_stauses}
    fixed = df["status"].map(lambda value: lookup.get(make_key(value)))
    log["status_fixed"] = int((fixed != df["status"]).sum())
    df["status"] = fixed

    # wrong place holders handlingg
    price = pd.to_numeric(df["quoted_price_pkr"], errors="coerce")
    invalid = price.isna() | (price <= 0) | (price == 9999999)
    log["invalid_prices_before"] = int(invalid.sum())
    price = price.mask(invalid)          # masking krke wrong values ko NaN kardiyaa
    df["price_source"] = np.where(invalid, "missing", "original")

    # galat price ko payment se wapis nikalna hai or fraud koo nhii yeahh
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

    #checking... price serivce ander hai kiyaa
    if services is not None:
        rng = services.set_index("service_id")
        low = df["service_id"].map(pd.to_numeric(rng["min_price_pkr"]))
        high = df["service_id"].map(pd.to_numeric(rng["max_price_pkr"]))
        outside = (price < low) | (price > high)
        log["prices_outside_service_range"] = int(outside.sum())

    #customers handling
    df["customer_found"] = df["customer_id"].isin(clean_cust["customer_id"])
    log["orphan_booking_rows"] = int((~df["customer_found"]).sum())
    return df, log


# inspect krn all colums ke dikhane ke liye ke kitne cells khali hain or kitni value different hain
def inspect_data(df):
    blanks = df.apply(lambda col: col.str.strip() == "").sum()
    return pd.DataFrame({"Column": df.columns,
                         "Blank cells": blanks.values,
                         "Unique values": df.nunique().values,
                         "Example": [df[c].iloc[0] for c in df.columns]})


# raw data mai wrong values count  krna
def count_invalid(name, raw, valid_areas):
    if name == "Customers":
        parts = {"Area not in official spelling":
                 int((raw["area"].isin(valid_areas)).sum()),
                 "City not 'Karachi'": int((raw["city"] != "Karachi").sum())}
    elif name == "Payments":
        parts = {"Method not in official spelling":
                 int((raw["method"].isin(official_methods)).sum()),
                 "Amount stored as text":
                 int(raw["amount_pkr"].str.contains("[A-Za-z]").sum())}
    else:
        price = pd.to_numeric(raw["quoted_price_pkr"], errors="coerce")
        parts = {"Price -1 or 9999999":
                 int(((price <= 0) | (price == 9999999)).sum()),
                 "Status not in official spelling":
                 int((~raw["status"].isin(official_stauses)).sum()),
                 "Date in day/month/year format":
                 int(raw["booked_at"].str.contains("/").sum())}
    return sum(parts.values()), parts

def validate_data(name, df, valid_areas, booking_ids=None, services=None):
    # clean data ko prr bhii check krna hai
    rules = []
    def add(rule, ok, detail=""):
        rules.append({"Rule": rule, "Result": "Pass" if ok else "Fail",
                      "Detail": detail})
    dup = int(df.duplicated().sum())
    add("No duplicate rows", dup == 0, f"{dup} duplicates")
    id_col = {"Customers": "customer_id", "Payments": "payment_id",
              "Bookings": "booking_id"}[name]
    add(f"{id_col} is unique", df[id_col].is_unique)

    if name == "Customers":
        bad = int((df["area"].isin(valid_areas)).sum())
        add("All areas are official names", bad == 0, f"{bad} invalid")
        add("City is only Karachi", set(df["city"]) == {"Karachi"})
        add("signup_date is a valid date", df["signup_date"].notna().all())

    elif name == "Payments":
        add("All methods are official",
            df["method"].isin(official_methods).all())
        add("Amount is numeric and positive",
            df["amount_pkr"].notna().all() and (df["amount_pkr"] > 0).all())
        add("paid_at is a valid date", df["paid_at"].notna().all())
        if booking_ids is not None:
            missing = int((~df["booking_id"].isin(booking_ids)).sum())
            add("Every booking_id exists in bookings", missing == 0,
                f"{missing} not found")
    else:
        add("All areas are official names", df["area"].isin(valid_areas).all())
        add("All statuses are official",
            df["status"].isin(official_stauses).all())
        add("booked_at and scheduled_for are valid dates",
            df["booked_at"].notna().all() and df["scheduled_for"].notna().all())
        price = df["quoted_price_pkr"]
        bad = int(((price <= 0) | (price == 9999999)).sum())
        add("No negative or placeholder prices", bad == 0, f"{bad} found")
        if services is not None:
            rng = services.set_index("service_id")
            low = df["service_id"].map(pd.to_numeric(rng["min_price_pkr"]))
            high = df["service_id"].map(pd.to_numeric(rng["max_price_pkr"]))
            out = int(((price < low) | (price > high)).sum())
            add("Prices are inside the service price range", out == 0,
                f"{out} outside")
        early = int((df["scheduled_for"]
                     < df["booked_at"].dt.normalize()).sum())
        add("scheduled_for is not before booking date", early == 0,
            f"{early} found")
    return pd.DataFrame(rules)

def compare_data(name, raw, clean, invalid_total):
    # aik dta set ke before and after numbers
    blanks_before = int(raw.apply(lambda c: c.str.strip() == "").sum().sum())
    return {"Dataset": name,
            "Original rows": len(raw),
            "Original columns": raw.shape[1],
            "Duplicate rows": int(raw.duplicated().sum()),
            "Missing values (blank cells)": blanks_before,
            "Invalid values": invalid_total,
            "Cleaned rows": len(clean),
            "Cleaned columns": clean.shape[1],
            "Remaining missing values": int(clean.isna().sum().sum()),
            "Remaining duplicates": int(clean.duplicated().sum())}


# run_pipe line chalaya for checking all steps aik order mai chlte hain ke nhi
def run_pipeline(cust_raw, pay_raw, book_raw, services=None):
    # Tarteeb: customers -payments -bookings (bookings in dono par depend karti hai) sare results ek dictionary mein wapas aayenge
    # Official areas bookings file se lenge (wahan area already saaf hai)
    valid_areas = sorted(book_raw["area"].str.strip().unique())

    cust, log_c = clean_customers(cust_raw, valid_areas)
    pay, log_p = clean_payments(pay_raw)
    book, log_b = clean_bookings(book_raw, pay, cust, services)

    raws = {"Customers": cust_raw, "Payments": pay_raw, "Bookings": book_raw}
    cleans = {"Customers": cust, "Payments": pay, "Bookings": book}
    logs = {"Customers": log_c, "Payments": log_p, "Bookings": log_b}

    comparison, breakdown, validation = [], {}, {}
    for name in raws:
        total, parts = count_invalid(name, raws[name], valid_areas)
        breakdown[name] = parts
        comparison.append(compare_data(name, raws[name], cleans[name], total))
        validation[name] = validate_data(
            name, cleans[name], valid_areas,
            booking_ids=set(book["booking_id"]), services=services)

    return {"raw": raws, "clean": cleans, "logs": logs,
            # .T: table ko ulta kar dega taake metrics rows mein aayen
            "comparison": pd.DataFrame(comparison).set_index("Dataset").T,
            "breakdown": breakdown, "validation": validation,
            "valid_areas": valid_areas}

def generate_summary_report(results):
    # dataset csv mai save hoga
    rows = []
    for name in results["raw"]:
        for metric, value in results["comparison"][name].items():
            rows.append((name, metric, value))
        for metric, value in results["logs"][name].items():
            rows.append((name, "log: " + metric, value))
    return pd.DataFrame(rows, columns=["dataset", "metric", "value"])

# for cleaned file save
def export_cleaned_data(results, folder=""):
    try:
        for name, df in results["clean"].items():
            df.to_csv(f"{folder}{name.lower()}_cleaned.csv", index=False)
        generate_summary_report(results).to_csv(
            f"{folder}cleaning_summary_report.csv", index=False)
        return True
    except OSError as error:
        print(f"ERROR: files save nahi hui: {error}")
        return False


def pick_font():
    # font_stack se font lega jo uper bataya tha
    installed = {f.name for f in font_manager.fontManager.ttflist}
    for name in font_stack:
        if name in installed:
            return name
    return "DejaVu Sans"

def apply_chart_style():
    sns.set_theme(style="whitegrid")
    plt.rcParams.update({"font.family": pick_font(),
                         "axes.titleweight": "bold", "axes.titlesize": 13,
                         "axes.labelsize": 11, "figure.dpi": 110})


def generate_charts(book, pay):
    """3 charts aur har chart ka ek jumla insight return karta hai."""
    apply_chart_style()
    charts = []

    # Chart 1: Area ke hisab se bookings
    counts = book["area"].value_counts()
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(x=counts.values, y=counts.index, color=navy, ax=ax)
    ax.set_title("Number of Bookings by Area")
    ax.set_xlabel("Number of bookings")
    ax.set_ylabel("Area")
    for i, value in enumerate(counts.values):
        ax.text(value + counts.max() * 0.01, i, f"{value:,}",
                va="center", fontsize=9)
    fig.tight_layout()
    charts.append({"title": "Bookings by area", "fig": fig, "insight":
        f"{counts.index[0]} has the most bookings ({counts.iloc[0]:,}) and "
        f"{counts.index[-1]} the fewest ({counts.iloc[-1]:,})."})

    # Chart 2: Payment method ke hisab se average amount (fraud ke baghair)
    normal = pay[pay["is_flagged_fraud"] == 0]
    avg = normal.groupby("method")["amount_pkr"].mean().sort_values(
        ascending=False)
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(x=avg.index, y=avg.values, color=blue, ax=ax)
    ax.set_title("Average Payment Amount by Payment Method")
    ax.set_xlabel("Payment method")
    ax.set_ylabel("Average amount (PKR)")
    ax.tick_params(axis="x", rotation=20)
    for i, value in enumerate(avg.values):
        ax.text(i, value, f"{value:,.0f}", ha="center", va="bottom",
                fontsize=9)
    fig.tight_layout()
    charts.append({"title": "Payment amount by method", "fig": fig, "insight":
        f"Average payments range from PKR {avg.iloc[-1]:,.0f} "
        f"({avg.index[-1]}) to PKR {avg.iloc[0]:,.0f} ({avg.index[0]}); "
        f"fraud-flagged payments are excluded."})

    # Chart 3: Booking status channel ke saath (legend ke saath)
    table = (book.groupby(["status", "channel"]).size()
             .reset_index(name="bookings"))
    order = [s for s in official_stauses if s in set(book["status"])]
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(data=table, x="status", y="bookings", hue="channel",
                order=order, palette=[navy, blue, grey], ax=ax)
    ax.set_title("Booking Status Distribution by Channel")
    ax.set_xlabel("Booking status")
    ax.set_ylabel("Number of bookings")
    ax.legend(title="Channel")
    fig.tight_layout()
    share = (book["status"] == "Completed").mean() * 100
    top_channel = book["channel"].value_counts().index[0]
    charts.append({"title": "Booking status by channel", "fig": fig, "insight":
        f"{share:.1f}% of bookings are Completed, and {top_channel} is the "
        f"most used booking channel."})
    return charts

# STREAMLIT UI 
FILE_SLOTS = {
    "customers": "customers_messy.csv",
    "payments": "payments_messy.csv",
    "bookings": "bookings_messy.csv",
    "services": "services.csv",   # optional: sirf bookings ka price range check
}


def read_inputs(mode, uploads, data_dir):
    # Dono modes (upload / folder) ke liye files load karta hai.
    # Jo file na mile ya padhi na jaye wo None rahegi.
    frames, unreadable = {}, []
    for key, filename in FILE_SLOTS.items():
        if mode == "Upload CSV files":
            source = uploads.get(key)
            frame = load_data(source) if source is not None else None
            if source is not None and frame is None:
                unreadable.append(filename)
        else:
            frame = load_data(f"{data_dir}{filename}")
        frames[key] = frame
    return frames, unreadable

def to_csv_bytes(df):
    # DataFrame ko download ke liye CSV bytes mein badalna hai
    return df.to_csv(index=False).encode("utf-8")


def derive_areas(series):
    # Jab bookings file na ho to official areas customers file se nikalte hain:
    # ek jaisi spelling (make_key) ke group mein sab se zyada use hone wali
    # spelling ko official maana jata hai.
    s = series.str.strip()
    s = s[s != ""]
    keys = s.map(make_key)
    best = {}
    for key in keys.unique():
        if key:
            best[key] = s[keys == key].value_counts().index[0]
    return sorted(best.values())

def run_selected(cust_raw, pay_raw, book_raw, services, area_text=""):
    # run_pipeline ki tarah hi kaam karta hai, lekin jo file maujood ho sirf
    # usi ko clean karta hai. Cleaning/validation functions notebook wale hain.
    notes = []

    # Official areas: (1) user ne likhe, (2) bookings file, (3) customers se nikale
    if area_text.strip():
        valid_areas = sorted({a.strip() for a in area_text.split(",") if a.strip()})
        notes.append("Official areas aapki likhi hui list se liye gaye.")
    elif book_raw is not None:
        valid_areas = sorted(book_raw["area"].str.strip().unique())
    elif cust_raw is not None:
        valid_areas = derive_areas(cust_raw["area"])
        notes.append("Bookings file nahi hai, isliye official areas customers file "
                     "ki sab se common spelling se nikale gaye. Zyada sahi result "
                     "ke liye sidebar mein official areas khud likh dein.")
    else:
        valid_areas = []

    raws, cleans, logs = {}, {}, {}
    cust = pay = book = None

    if cust_raw is not None:
        cust, logs["Customers"] = clean_customers(cust_raw, valid_areas)
        raws["Customers"], cleans["Customers"] = cust_raw, cust
    if pay_raw is not None:
        pay, logs["Payments"] = clean_payments(pay_raw)
        raws["Payments"], cleans["Payments"] = pay_raw, pay
    if book_raw is not None:
        # Jo file maujood nahi uski jagah khali/neutral table dete hain
        pay_for_book = pay if pay is not None else pd.DataFrame({
            "booking_id": pd.Series(dtype=str),
            "amount_pkr": pd.Series(dtype=float),
            "is_flagged_fraud": pd.Series(dtype="Int64")})
        cust_for_book = cust if cust is not None else pd.DataFrame(
            {"customer_id": book_raw["customer_id"].str.strip()})
        book, logs["Bookings"] = clean_bookings(book_raw, pay_for_book,
                                                cust_for_book, services)
        if cust is None:
            logs["Bookings"].pop("orphan_booking_rows", None)
            book = book.drop(columns=["customer_found"])
            notes.append("Customers file nahi hai, isliye bookings ka customer match check skip hua.")
        if pay is None:
            notes.append("Payments file nahi hai, isliye galat prices payment se recover nahi ho sake.")
        raws["Bookings"], cleans["Bookings"] = book_raw, book

    comparison, breakdown, validation = [], {}, {}
    booking_ids = set(book["booking_id"]) if book is not None else None
    for name in raws:
        total, parts = count_invalid(name, raws[name], valid_areas)
        breakdown[name] = parts
        comparison.append(compare_data(name, raws[name], cleans[name], total))
        validation[name] = validate_data(
            name, cleans[name], valid_areas,
            booking_ids=booking_ids, services=services)

    return {"raw": raws, "clean": cleans, "logs": logs,
            "comparison": pd.DataFrame(comparison).set_index("Dataset").T,
            "breakdown": breakdown, "validation": validation,
            "valid_areas": valid_areas, "notes": notes}

def _bar(series, title, xlabel, ylabel, color, horizontal=False):
    fig, ax = plt.subplots(figsize=(8, 5))
    labels = series.index.astype(str)
    if horizontal:
        sns.barplot(x=series.values, y=labels, color=color, ax=ax)
    else:
        sns.barplot(x=labels, y=series.values, color=color, ax=ax)
        ax.tick_params(axis="x", rotation=20)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.bar_label(ax.containers[0], fmt="%g", fontsize=9, padding=2)
    fig.tight_layout()
    return fig


def customer_charts(cust):
    out = []
    counts = cust["area"].value_counts()
    if len(counts):
        out.append(("Customers", "Customers by area",
                    _bar(counts, "Number of Customers by Area", "Number of customers",
                         "Area", navy, horizontal=True),
                    f"{counts.index[0]} has the most customers ({counts.iloc[0]:,}) "
                    f"and {counts.index[-1]} the fewest ({counts.iloc[-1]:,})."))
    months = cust["signup_date"].dropna().dt.to_period("M").value_counts().sort_index()
    if len(months):
        out.append(("Customers", "Signups per month",
                    _bar(months, "Customer Signups per Month", "Month",
                         "Number of signups", blue),
                    f"Signups peak in {months.idxmax()} with {months.max():,} new customers."))
    email = pd.Series({"Email available": int(cust["email"].notna().sum()),
                       "Email missing": int(cust["email"].isna().sum())})
    share = email["Email available"] / max(email.sum(), 1) * 100
    out.append(("Customers", "Email availability",
                _bar(email, "Customers With and Without Email", "", "Number of customers", grey),
                f"{share:.1f}% of customers have an email address on file."))
    return out


def payment_charts(pay):
    out = []
    normal = pay[pay["is_flagged_fraud"] == 0]
    avg = normal.groupby("method")["amount_pkr"].mean().sort_values(ascending=False)
    if len(avg):
        out.append(("Payments", "Average amount by method",
                    _bar(avg, "Average Payment Amount by Payment Method",
                         "Payment method", "Average amount (PKR)", blue),
                    f"Average payments range from PKR {avg.iloc[-1]:,.0f} ({avg.index[-1]}) "
                    f"to PKR {avg.iloc[0]:,.0f} ({avg.index[0]}); fraud-flagged payments are excluded."))
    by_method = pay["method"].value_counts()
    if len(by_method):
        out.append(("Payments", "Payments by method",
                    _bar(by_method, "Number of Payments by Method", "Payment method",
                         "Number of payments", navy),
                    f"{by_method.index[0]} is the most used payment method ({by_method.iloc[0]:,} payments)."))
    flag = pay["is_flagged_fraud"].map({0: "Normal", 1: "Flagged as fraud"}).value_counts()
    if len(flag):
        total = int(flag.sum())
        out.append(("Payments", "Fraud flags",
                    _bar(flag, "Normal vs Fraud-Flagged Payments", "", "Number of payments", grey),
                    f"{flag.get('Flagged as fraud', 0) / total * 100:.1f}% of payments are flagged as fraud."))
    return out


def booking_charts(book):
    out = []
    counts = book["area"].value_counts()
    if len(counts):
        out.append(("Bookings", "Bookings by area",
                    _bar(counts, "Number of Bookings by Area", "Number of bookings",
                         "Area", navy, horizontal=True),
                    f"{counts.index[0]} has the most bookings ({counts.iloc[0]:,}) "
                    f"and {counts.index[-1]} the fewest ({counts.iloc[-1]:,})."))
    status = book["status"].value_counts()
    status = status.reindex([s for s in official_stauses if s in status.index])
    if len(status):
        share = (book["status"] == "Completed").mean() * 100
        out.append(("Bookings", "Bookings by status",
                    _bar(status, "Number of Bookings by Status", "Booking status",
                         "Number of bookings", blue),
                    f"{share:.1f}% of bookings are Completed."))
    channel = book["channel"].value_counts()
    if len(channel):
        out.append(("Bookings", "Bookings by channel",
                    _bar(channel, "Number of Bookings by Channel", "Channel",
                         "Number of bookings", grey),
                    f"{channel.index[0]} is the most used booking channel ({channel.iloc[0]:,} bookings)."))
    return out


def build_charts(results):
    # Bookings + Payments dono hon to notebook ke 3 charts, warna jo file ho uske.
    apply_chart_style()
    clean, out = results["clean"], []
    if "Bookings" in clean and "Payments" in clean:
        for c in generate_charts(clean["Bookings"], clean["Payments"]):
            out.append(("Bookings & Payments", c["title"], c["fig"], c["insight"]))
    else:
        if "Bookings" in clean:
            out += booking_charts(clean["Bookings"])
        if "Payments" in clean:
            out += payment_charts(clean["Payments"])
    if "Customers" in clean:
        out += customer_charts(clean["Customers"])
    return out

def show_table(df):
    st.dataframe(df, use_container_width=True)


def main():
    st.set_page_config(page_title="Sahulat Data Cleaning", page_icon="o",
                       layout="wide")
    st.title(" Sahulat Data Cleaning")
    st.caption("Upload three messy files, clean the data, view charts, and download the cleaned CSV.")

    #Sidebar: input
    st.sidebar.header("1. Data files")
    mode = st.sidebar.radio("Where can I get the files from?",
                            ["Upload CSV files", "Folder path"])
    uploads, data_dir = {}, ""
    if mode == "Upload CSV files":
        for key, (filename, required) in FILE_SLOTS.items():
            label = filename + ("" if required else " (optional)")
            uploads[key] = st.sidebar.file_uploader(label, type="csv",
                                                    key=f"up_{key}")
    else:
        data_dir = st.sidebar.text_input(
            "Folder path (leave blank to use the current folder).", value="")
        st.sidebar.caption("For example: data/ (make sure to include / at the end).")

    run_clicked = st.sidebar.button("Run cleaning", type="primary")

    #Run pipeline 
    if run_clicked:
        frames, missing = read_inputs(mode, uploads, data_dir)
        if missing:
            st.session_state.pop("results", None)
            st.error("These required files could not be loaded:"
                     + ", ".join(missing)
                     + ". Please check the file name, file path, or whether the file is empty or corrupted.")
        else:
            try:
                with st.spinner("Cleaning in progress..."):
                    st.session_state["results"] = run_pipeline(
                        frames["customers"], frames["payments"],
                        frames["bookings"], frames["services"])
                st.success("Cleaning Successful!")
            except KeyError as error:
                st.session_state.pop("results", None)
                st.error(f"A required column was not found in one of the files: {error}. "
                         "Please upload the correct file in the appropriate slot.")
            except Exception as error:
                st.session_state.pop("results", None)
                st.error(f"Error occurred during cleaning!: {error}")

    results = st.session_state.get("results")
    if results is None:
        st.info("Select the files from the left sidebar and click **Run Cleaning**.")
        return

    tabs = st.tabs(["1. Inspect raw data", "2. Cleaning log",
                    "3. Before / After", "4. Validation",
                    "5. Charts", "6. Export"])

    # Tab 1: raw data inspection
    with tabs[0]:
        for name, frame in results["raw"].items():
            st.subheader(f"{name}: {frame.shape[0]:,} rows, {frame.shape[1]} columns")
            show_table(inspect_data(frame))

    # Tab 2: cleaning log + invalid values in raw data 
    with tabs[1]:
        for name in results["raw"]:
            st.subheader(name)
            col_a, col_b = st.columns(2)
            with col_a:
                st.markdown("**Cleaning steps log**")
                show_table(pd.DataFrame(list(results["logs"][name].items()),
                                        columns=["Step", "Count"]))
            with col_b:
                st.markdown("**Invalid values (raw data)**")
                show_table(pd.DataFrame(list(results["breakdown"][name].items()),
                                        columns=["Invalid value type (raw data)",
                                                 "Count"]))

    # Tab 3: before / after
    with tabs[2]:
        st.subheader("Before and after comparison")
        show_table(results["comparison"])
        st.markdown("**Cleaned data preview**")
        for name, frame in results["clean"].items():
            with st.expander(f"{name} (cleaned) - pehli 50 rows"):
                show_table(frame.head(50))

    #  Tab 4: validation
    with tabs[3]:
        for name, table in results["validation"].items():
            passed = int((table["Result"] == "Pass").sum())
            st.subheader(f"{name}: {passed} of {len(table)} checks passed")
            show_table(table)

    #  Tab 5: charts 
    with tabs[4]:
        try:
            charts = generate_charts(results["clean"]["Bookings"],
                                     results["clean"]["Payments"])
            for number, chart in enumerate(charts, start=1):
                st.subheader(f"Chart {number}: {chart['title']}")
                st.pyplot(chart["fig"])
                st.info("Insight: " + chart["insight"])
                plt.close(chart["fig"])
        except Exception as error:
            st.error(f"Unable to generate charts: {error}")

    # Tab 6: export
    with tabs[5]:
        st.subheader("Download the cleaned files.")
        for name, frame in results["clean"].items():
            st.download_button(f"⬇ {name.lower()}_cleaned.csv",
                               data=to_csv_bytes(frame),
                               file_name=f"{name.lower()}_cleaned.csv",
                               mime="text/csv", key=f"dl_{name}")
        st.download_button("⬇ cleaning_summary_report.csv",
                           data=to_csv_bytes(generate_summary_report(results)),
                           file_name="cleaning_summary_report.csv",
                           mime="text/csv", key="dl_summary")

        st.divider()
        st.markdown("**Or save them in the server folder**"
                    "(the notebook's `export_cleaned_data` folder)")
        folder = st.text_input("Save folder (leave blank to use the current folder).",
                               value="", key="save_folder")
        if st.button("Save to folder"):
            if export_cleaned_data(results, folder):
                st.success("Files have been saved successfully.")
            else:
                st.error("An error occurred during export.")


if __name__ == "__main__":
    main()
