# Hackathon
# Sahulat Data Cleaning

A Streamlit app that cleans the messy Sahulat data files and shows what changed.
Built for **FemHack 2026 x Saylani**, AI & Data Science track, Basic level (Data Cleaning track).

## About Sahulat
Sahulat is a proposed Pakistani super app where households book, pay for and track
everyday services such as home services, health appointments, bills and tutoring.
This project builds one piece of it: cleaning the data behind bookings, customers and payments.

## What the app does
- Upload any one or more of `customers_messy.csv`, `payments_messy.csv`, `bookings_messy.csv`
  (and optionally `services.csv` for the price range check).
- Cleans each file:
  - removes duplicate rows
  - fixes inconsistent area names, payment methods and booking statuses
  - converts mixed date formats into real dates
  - converts text amounts (for example "PKR 2500") into numbers
  - replaces invalid prices (-1, 9999999) with missing values and recovers them from payments when possible
  - handles missing emails and the short city form "KHI"
- Shows before and after counts for rows, duplicates, blanks and invalid values.
- Runs validation checks on the cleaned data (Pass / Fail for each rule).
- Draws 3 charts, each with a one-line insight.
- Exports cleaned CSV files and a summary report.

## How to run
```bash
pip install -r requirements.txt
streamlit run app.py
```
Then upload your CSV files in the sidebar and click **Run cleaning**.

## Project files
| File | Purpose |
|------|---------|
| `app.py` | Streamlit app (cleaning functions + user interface) |
| `requirements.txt` | Python packages |
| `Sahulat_Flowcharts.pdf` | Flowcharts of the app and the cleaning steps |

## Error handling
Missing, empty or unreadable files, files with missing columns, and empty uploads show a
clear message in the app instead of crashing.

## Tech stack
Python 3, Pandas, NumPy, Matplotlib, Seaborn, Streamlit.

## Known limitations
- If the bookings file is not uploaded, official area names are taken from the most common
  spelling in the customers file (or from the list typed in the sidebar).
- The data used is the synthetic Sahulat Data Pack only.

## Author
Umaima Ansari | FemHack 2026, Batch 16
