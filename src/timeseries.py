"""Time-series analysis: forecasting the default rate of each monthly loan vintage.

Compares three forecasts of the 2015 vintages' default rates:
  * naive      - average of the last 12 months in the training/validation history
  * SARIMAX    - ARMA(1,1) on the vintage default rate with unemployment as an outside driver
  * ML bottom-up - average loan-level PD from the ensemble for that month's loans

The SARIMAX level forecast is also used to recalibrate the ensemble's PDs (a hybrid model:
time series for the level of risk, machine learning for the ranking of borrowers).
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd


def vintage_series(df: pd.DataFrame, min_loans=100) -> pd.DataFrame:
    s = df.groupby("issue_month").agg(rate=("default", "mean"), n=("default", "size"))
    s = s[s.n >= min_loans]
    s = s.asfreq("MS")
    s["rate"] = s["rate"].interpolate()
    return s.dropna(subset=["rate"])


def sarimax_forecast(history: pd.DataFrame, months: pd.DatetimeIndex, macro: pd.DataFrame | None) -> pd.Series:
    """SARIMAX(1,0,1) forecast of the vintage default rate for `months`, using only `history`.

    Forecasts run from the month after the history ends to the last month asked for; unemployment
    (already lagged one month) is the outside driver.
    """
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    hist = vintage_series(history)
    horizon = pd.date_range(hist.index[-1] + pd.offsets.MonthBegin(1), max(months), freq="MS")
    exog_h = exog_f = None
    if macro is not None:
        exog_h = macro.reindex(hist.index)[["unrate"]].ffill().bfill()
        exog_f = macro.reindex(horizon)[["unrate"]].ffill().bfill()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = SARIMAX(hist["rate"], exog=exog_h, order=(1, 0, 1), trend="c").fit(disp=False)
        fc = pd.Series(res.get_forecast(steps=len(horizon), exog=exog_f).predicted_mean.to_numpy(), index=horizon)
    return fc.reindex(pd.DatetimeIndex(months))


def recalibrate_to_level(pd_: np.ndarray, months: pd.Series, target: pd.Series) -> np.ndarray:
    """Hybrid PD: keep the ML model's ranking, take the default *level* from the time-series forecast.

    Within each issue month every PD is shifted by the same amount on the log-odds scale, so that the
    month's average PD equals the forecast default rate. The order of loans within a month is unchanged.
    """
    p = np.clip(pd_, 1e-6, 1 - 1e-6)
    z = np.log(p / (1 - p))
    out = p.copy()
    m = pd.to_datetime(months).to_numpy()
    fallback = float(target.mean())
    for month in np.unique(m):
        idx = m == month
        goal = target.get(pd.Timestamp(month), np.nan)
        goal = fallback if not np.isfinite(goal) else float(goal)
        lo, hi = -5.0, 5.0
        for _ in range(60):  # bisection: the mean PD increases with the shift
            mid = (lo + hi) / 2
            if (1 / (1 + np.exp(-(z[idx] + mid)))).mean() < goal:
                lo = mid
            else:
                hi = mid
        out[idx] = 1 / (1 + np.exp(-(z[idx] + (lo + hi) / 2)))
    return out


def forecast_vintages(history: pd.DataFrame, test: pd.DataFrame, test_pd: np.ndarray,
                      macro: pd.DataFrame | None) -> tuple[pd.DataFrame, dict]:
    hist = vintage_series(history)
    actual = vintage_series(test)
    out = pd.DataFrame({"actual": actual["rate"]})
    out["naive"] = hist["rate"].iloc[-12:].mean()

    out["sarimax"] = sarimax_forecast(history, actual.index, macro).to_numpy()

    ml = pd.Series(test_pd, index=test.index).groupby(test["issue_month"]).mean()
    out["ml_bottom_up"] = ml.reindex(out.index).to_numpy()

    mae = {c: float((out[c] - out["actual"]).abs().mean()) for c in ["naive", "sarimax", "ml_bottom_up"]}
    return out, mae


def stability_by_quarter(test: pd.DataFrame, pd_: np.ndarray) -> pd.DataFrame:
    """AUC of the model for each quarter of the test year (does performance drift?)."""
    from sklearn.metrics import roc_auc_score

    q = test["issue_d"].dt.to_period("Q").astype(str)
    rows = []
    for k in sorted(q.unique()):
        m = (q == k).to_numpy()
        if test["default"].to_numpy()[m].std() > 0:
            rows.append({"quarter": k, "loans": int(m.sum()), "default_rate": test["default"].to_numpy()[m].mean(),
                         "AUC": roc_auc_score(test["default"].to_numpy()[m], pd_[m])})
    return pd.DataFrame(rows)
