import io
import urllib.request
import zipfile
from pathlib import Path

import lifetimes
import pandas as pd

RETAIL_URL = "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip"


def download_data(data_dir):
    # get the raw data if it is not there yet
    data_dir.mkdir(exist_ok=True)

    # CDNOW is in the lifetimes package (with a header line)
    if not (data_dir / "CDNOW_master.txt").exists():
        src = Path(lifetimes.__file__).parent / "datasets" / "CDNOW_master.txt"
        lines = src.read_text().splitlines(keepends=True)
        (data_dir / "CDNOW_master.txt").write_text("".join(lines[1:]))

    # Online Retail II from UCI
    if not (data_dir / "online_retail_II.xlsx").exists():
        print("downloading", RETAIL_URL)
        with urllib.request.urlopen(RETAIL_URL) as r:
            zipfile.ZipFile(io.BytesIO(r.read())).extract("online_retail_II.xlsx", data_dir)


def clean_cdnow(raw):
    df = raw.copy()
    df.columns = ["customer_id", "date", "quantity", "amount"]
    df["date"] = pd.to_datetime(df["date"].astype(str), format="%Y%m%d")
    return df


def clean_retail(raw):
    df = raw.rename(columns={"Customer ID": "customer_id", "InvoiceDate": "date", "Quantity": "quantity", "Price": "price"})
    df = df.dropna(subset=["customer_id"])
    # remove cancelled invoices
    df = df[~df["Invoice"].astype(str).str.startswith("C")]
    df = df[(df["quantity"] > 0) & (df["price"] > 0)]
    # postage, fees etc. are not products
    df = df[~df["StockCode"].isin(["POST", "DOT", "M", "C2", "D", "BANK CHARGES", "ADJUST", "AMAZONFEE"])]
    df["customer_id"] = df["customer_id"].astype(int)
    df["amount"] = df["quantity"] * df["price"]
    df["date"] = df["date"].dt.normalize()
    return df


def to_daily(df):
    # one row per customer per day
    return df.groupby(["customer_id", "date"], as_index=False)[["quantity", "amount"]].sum()


def split_data(daily, start, cal_weeks, cohort_weeks, hold_weeks=None):
    # by default the holdout has the same length as the calibration
    if hold_weeks is None:
        hold_weeks = cal_weeks
    start = pd.Timestamp(start)
    cal_end = start + pd.Timedelta(weeks=cal_weeks)
    hold_end = cal_end + pd.Timedelta(weeks=hold_weeks)

    # keep customers whose first purchase is early in the calibration period
    first = daily.groupby("customer_id")["date"].min()
    cohort = first[first < start + pd.Timedelta(weeks=cohort_weeks)].index
    daily = daily[daily["customer_id"].isin(cohort)]

    cal = daily[daily["date"] < cal_end]
    hold = daily[(daily["date"] >= cal_end) & (daily["date"] < hold_end)]
    return cal, hold, cal_end


def drop_big_spenders(cal, hold, q=0.99):
    # wholesale outliers, computed on calibration only
    spend = cal.groupby("customer_id")["amount"].sum()
    big = spend[spend > spend.quantile(q)].index
    return cal[~cal["customer_id"].isin(big)], hold[~hold["customer_id"].isin(big)], big


def make_features(cal, hold, cal_end):
    g = cal.groupby("customer_id")
    first = g["date"].min()
    last = g["date"].max()
    # weeks between two consecutive purchases
    gaps = cal.sort_values("date").groupby("customer_id")["date"].diff().dt.days / 7

    df = pd.DataFrame()
    df["frequency"] = g.size() - 1
    df["recency"] = (last - first).dt.days / 7
    df["T"] = (cal_end - first).dt.days / 7
    df["monetary"] = g["amount"].mean()
    df["gap_mean"] = gaps.groupby(cal["customer_id"]).mean()  # NaN if only 1 purchase
    df["gap_std"] = gaps.groupby(cal["customer_id"]).std()
    df["rate"] = df["frequency"] / df["T"]  # repeat purchases per week
    df["weeks_since_last"] = df["T"] - df["recency"]

    df["n_holdout"] = hold.groupby("customer_id").size()
    df["n_holdout"] = df["n_holdout"].fillna(0).astype(int)
    df["churn"] = (df["n_holdout"] == 0).astype(int)
    return df
