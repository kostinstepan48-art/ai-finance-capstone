"""Generate a fake LendingClub-style file to test the pipeline end to end.

The numbers are made up: use it only to check the code runs, never for results.
    python tests/make_synthetic.py --n 60000
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=60_000)
ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "data" / "synthetic_loans.csv"))
a = ap.parse_args()
rng = np.random.default_rng(0)
n = a.n

months = pd.date_range("2009-01-01", "2015-12-01", freq="MS")
weights = np.linspace(1, 8, len(months)); weights /= weights.sum()
issue = rng.choice(months, n, p=weights)
fico_low = np.clip(rng.normal(695, 30, n), 660, 845).round(-1 + 1) // 5 * 5
dti = np.clip(rng.gamma(4, 4.5, n), 0, 40)
inc = np.exp(rng.normal(11.0, 0.5, n))
revol_util = np.clip(rng.normal(55, 22, n), 0, 100)
inq = rng.poisson(0.8, n)
emp = rng.choice(["< 1 year", "1 year", "3 years", "5 years", "10+ years", "n/a"], n)
home = rng.choice(["RENT", "MORTGAGE", "OWN"], n, p=[0.45, 0.45, 0.1])
purpose = rng.choice(["debt_consolidation", "credit_card", "home_improvement", "small_business", "other"], n, p=[.55, .25, .08, .04, .08])
risk = -(fico_low - 700) / 40 + (dti - 18) / 12 + (revol_util - 55) / 40 + 0.3 * inq + 0.5 * (purpose == "small_business")
grade_idx = np.clip(np.digitize(risk + rng.normal(0, 0.6, n), np.linspace(-2, 2.5, 34)), 0, 34)
sub_grade = np.array([f"{'ABCDEFG'[i // 5]}{i % 5 + 1}" for i in grade_idx])
int_rate = 6 + grade_idx * 0.6 + rng.normal(0, 0.3, n)
loan = rng.choice(np.arange(1000, 35001, 500), n)
r = int_rate / 1200
installment = loan * r / (1 - (1 + r) ** -36)
unrate = np.interp((issue - issue.min()).astype("timedelta64[D]").astype(float), [0, 2500], [9.5, 5.0])
logit = -2.2 + 0.7 * risk + 0.15 * (unrate - 7) + rng.normal(0, 0.3, n)
default = rng.random(n) < 1 / (1 + np.exp(-logit))
paid_frac = np.where(default, rng.uniform(0.05, 0.8, n), 1.0)
prepay = np.where(~default & (rng.random(n) < 0.4), rng.uniform(0.6, 0.95, n), 1.0)
recoveries = np.where(default, loan * rng.uniform(0, 0.1, n), 0)
total_pymnt = installment * 36 * paid_frac * prepay + (loan * (1 - prepay) * (prepay < 1)) + recoveries
descs = ["I want to consolidate my credit cards into one lower payment. Stable job for 8 years.",
         "Need money for medical bills, things have been hard lately.",
         "Paying off high interest debt, I have a clear plan to repay in 3 years.",
         "Starting a small business selling furniture online.", ""]

df = pd.DataFrame({
    "loan_amnt": loan, "funded_amnt": loan, "term": " 36 months", "int_rate": int_rate.round(2),
    "installment": installment.round(2), "grade": [s[0] for s in sub_grade], "sub_grade": sub_grade,
    "emp_length": emp, "home_ownership": home, "annual_inc": inc.round(0),
    "verification_status": rng.choice(["Verified", "Source Verified", "Not Verified"], n),
    "issue_d": pd.DatetimeIndex(issue).strftime("%b-%Y"),
    "loan_status": np.where(default, "Charged Off", "Fully Paid"), "purpose": purpose,
    "addr_state": rng.choice(["CA", "NY", "TX", "FL", "IL", "NJ"], n), "dti": dti.round(2),
    "delinq_2yrs": rng.poisson(0.3, n), "earliest_cr_line": pd.DatetimeIndex(issue - pd.to_timedelta(rng.integers(1000, 9000, n), "D")).strftime("%b-%Y"),
    "fico_range_low": fico_low, "fico_range_high": fico_low + 4, "inq_last_6mths": inq,
    "open_acc": rng.poisson(11, n), "pub_rec": rng.poisson(0.2, n), "revol_bal": (inc * rng.uniform(0.05, 0.4, n)).round(0),
    "revol_util": revol_util.round(1), "total_acc": rng.poisson(25, n), "mort_acc": rng.poisson(1.5, n),
    "pub_rec_bankruptcies": rng.poisson(0.1, n), "desc": rng.choice(descs, n),
    "total_pymnt": total_pymnt.round(2), "collection_recovery_fee": (recoveries * 0.1).round(2),
})
Path(a.out).parent.mkdir(exist_ok=True)
df.to_csv(a.out, index=False)
print(f"wrote {len(df):,} synthetic loans to {a.out}")
