"""Loading LendingClub loans, building leakage-free features, macro data and the time split."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from . import config

# Columns read from the raw file. Everything a lender sees *at application time*
# plus three outcome columns used ONLY to build the target and the realised return.
RAW_COLS = [
    "loan_amnt", "funded_amnt", "term", "int_rate", "installment", "grade", "sub_grade",
    "emp_length", "home_ownership", "annual_inc", "verification_status", "issue_d",
    "purpose", "addr_state", "dti", "delinq_2yrs", "earliest_cr_line", "fico_range_low",
    "fico_range_high", "inq_last_6mths", "open_acc", "pub_rec", "revol_bal", "revol_util",
    "total_acc", "mort_acc", "pub_rec_bankruptcies", "desc",
    # outcome columns (never features)
    "loan_status", "total_pymnt", "collection_recovery_fee",
]

NUMERIC_FEATURES = [
    "loan_amnt", "int_rate", "installment", "annual_inc_log", "dti", "delinq_2yrs", "fico",
    "inq_last_6mths", "open_acc", "pub_rec", "revol_bal_log", "revol_util", "total_acc",
    "mort_acc", "pub_rec_bankruptcies", "emp_length_yrs", "credit_hist_months",
    "loan_to_income", "payment_to_income",
]
CATEGORICAL_FEATURES = ["sub_grade", "home_ownership", "verification_status", "purpose", "addr_state"]
MACRO_FEATURES = ["unrate", "fedfunds", "unrate_chg_3m"]

DEFAULT_STATUSES = {"Charged Off", "Default", "Does not meet the credit policy. Status:Charged Off"}
PAID_STATUSES = {"Fully Paid", "Does not meet the credit policy. Status:Fully Paid"}


def _to_pct(s: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(s):
        return s.astype(float)
    return pd.to_numeric(s.astype(str).str.strip().str.rstrip("%"), errors="coerce")


def _emp_length(s: pd.Series) -> pd.Series:
    s = s.astype(str)
    years = pd.to_numeric(s.str.extract(r"(\d+)")[0], errors="coerce")
    years[s.str.contains("<")] = 0.0
    return years


def load_loans(path, nrows: int | None = None) -> pd.DataFrame:
    """Read the LendingClub file and return matured 36-month loans with features and outcomes."""
    df = pd.read_csv(path, usecols=lambda c: c in RAW_COLS, nrows=nrows, low_memory=False)
    missing = set(RAW_COLS) - set(df.columns)
    if missing:
        warnings.warn(f"Columns not in file (will be skipped or imputed): {sorted(missing)}")
        for c in missing:
            df[c] = np.nan

    df = df.dropna(subset=["issue_d", "loan_status"])  # drops the summary rows at the end of the file
    df["issue_d"] = pd.to_datetime(df["issue_d"], format="%b-%Y", errors="coerce")
    df["term_months"] = pd.to_numeric(df["term"].astype(str).str.extract(r"(\d+)")[0], errors="coerce")
    df = df[
        df["issue_d"].between(config.START_DATE, config.TEST_END)
        & (df["term_months"] == config.TERM_MONTHS)
        & df["loan_status"].isin(DEFAULT_STATUSES | PAID_STATUSES)
    ].copy()

    # --- target and realised economics -----------------------------------
    df["default"] = df["loan_status"].isin(DEFAULT_STATUSES).astype(int)
    # Total return on the money lent over the life of the loan. Gross = what the borrower paid
    # back (incl. recoveries, minus collection fees); net = after the investor servicing fee.
    received = df["total_pymnt"] - df["collection_recovery_fee"].fillna(0)
    df["gross_return"] = received / df["funded_amnt"] - 1.0
    df["realized_return"] = (received - config.SERVICE_FEE * df["total_pymnt"]) / df["funded_amnt"] - 1.0

    # --- application-time features ---------------------------------------
    df["int_rate"] = _to_pct(df["int_rate"])
    df["revol_util"] = _to_pct(df["revol_util"])
    df["emp_length_yrs"] = _emp_length(df["emp_length"])
    df["fico"] = (df["fico_range_low"] + df["fico_range_high"]) / 2
    ecl = pd.to_datetime(df["earliest_cr_line"], format="%b-%Y", errors="coerce")
    df["credit_hist_months"] = (df["issue_d"] - ecl).dt.days / 30.44
    df["annual_inc_log"] = np.log1p(df["annual_inc"].clip(lower=0))
    df["revol_bal_log"] = np.log1p(df["revol_bal"].clip(lower=0))
    inc = df["annual_inc"].replace(0, np.nan)
    df["loan_to_income"] = df["loan_amnt"] / inc
    df["payment_to_income"] = df["installment"] * 12 / inc
    df["desc"] = df["desc"].fillna("").astype(str).str.replace(r"Borrower added on \d+/\d+/\d+ >", " ", regex=True).str.strip()
    for c in CATEGORICAL_FEATURES:
        df[c] = df[c].astype("object")
    df["issue_month"] = df["issue_d"].dt.to_period("M").dt.to_timestamp()
    return df.reset_index(drop=True)


# --- Macro data (time-series context) -----------------------------------------
FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}"
FRED_SERIES = {"UNRATE": "unrate", "FEDFUNDS": "fedfunds", "GS3": "gs3"}  # GS3: 3-year Treasury yield


def load_macro() -> pd.DataFrame | None:
    """Monthly US unemployment, Fed funds rate and 3-year Treasury yield from FRED, lagged one month.

    A month's figure is only published the following month, so at issue month t the
    lender only knows t-1. The shift(1) below removes that look-ahead.
    """
    config.DATA_DIR.mkdir(exist_ok=True)
    frames = []
    for sid, name in FRED_SERIES.items():
        path = config.DATA_DIR / f"{sid}.csv"
        try:
            if not path.exists():
                import io, ssl, urllib.request

                import certifi  # python.org builds of Python lack system certificates

                ctx = ssl.create_default_context(cafile=certifi.where())
                with urllib.request.urlopen(FRED_URL.format(sid=sid), context=ctx, timeout=30) as r:
                    path.write_bytes(r.read())
            s = pd.read_csv(path)
        except Exception as e:  # offline or FRED unavailable
            warnings.warn(f"Could not load FRED series {sid} ({e}); macro features skipped.")
            return None
        s.columns = ["date", name]
        s["date"] = pd.to_datetime(s["date"])
        s[name] = pd.to_numeric(s[name], errors="coerce")
        frames.append(s.set_index("date"))
    m = pd.concat(frames, axis=1).sort_index().shift(1)
    m["unrate_chg_3m"] = m["unrate"] - m["unrate"].shift(3)
    return m


def riskfree_return(yield_pct: np.ndarray | pd.Series, months: int = config.TERM_MONTHS) -> np.ndarray:
    """Return over life of a risk-free loan with the same 36-month amortisation as a LendingClub loan.

    Lending at the Treasury yield y with equal monthly payments returns 36 * payment - 1 per dollar.
    This is the like-for-like risk-free benchmark for a loan's total return over its life.
    """
    r = np.asarray(yield_pct, dtype=float) / 100 / 12
    pmt = np.where(r > 0, r / (1 - (1 + r) ** -months), 1 / months)
    return months * pmt - 1


def add_macro(df: pd.DataFrame, macro: pd.DataFrame | None) -> pd.DataFrame:
    if macro is None:
        return df
    return df.merge(macro, left_on="issue_month", right_index=True, how="left")


def time_split(df: pd.DataFrame):
    tr = df[df["issue_d"] <= config.TRAIN_END]
    va = df[(df["issue_d"] > config.TRAIN_END) & (df["issue_d"] <= config.VAL_END)]
    te = df[(df["issue_d"] > config.VAL_END) & (df["issue_d"] <= config.TEST_END)]
    return tr.reset_index(drop=True), va.reset_index(drop=True), te.reset_index(drop=True)
