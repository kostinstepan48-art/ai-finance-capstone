"""Walk-forward (expanding-window) evaluation: does the result hold in other years?

For each test year T the whole method is rerun using only data from before T:
    train = 2009 .. T-2,  validation = T-1,  test = T
Hyperparameters are the ones tuned in the main run (2015 fold), so nothing is tuned on these
test years either. The 2015 fold is the main run itself.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from . import data, economics, models, timeseries
from .features import make_preprocessor
from .unsupervised import BorrowerSegmenter


def split_years(df: pd.DataFrame, test_year: int):
    y = df["issue_d"].dt.year
    tr, va, te = df[y <= test_year - 2], df[y == test_year - 1], df[y == test_year]
    return tr.reset_index(drop=True), va.reset_index(drop=True), te.reset_index(drop=True)


def run_fold(df: pd.DataFrame, macro, test_year: int, params: dict, rate: float, fast=False) -> dict:
    tr, va, te = split_years(df, test_year)
    seg = BorrowerSegmenter(k_range=range(3, 6) if fast else range(3, 9)).fit(tr)
    tr, va, te = seg.transform(tr), seg.transform(va), seg.transform(te)
    numeric = data.NUMERIC_FEATURES + ["anomaly_score"] + (data.MACRO_FEATURES if macro is not None else [])
    pre = make_preprocessor(numeric, data.CATEGORICAL_FEATURES + ["segment"]).fit(tr)
    X = {k: pre.transform(d).astype(np.float32) for k, d in [("tr", tr), ("va", va), ("te", te)]}
    y = {"tr": tr.default.to_numpy(), "va": va.default.to_numpy(), "te": te.default.to_numpy()}

    logit = models.fit_logit(X["tr"], y["tr"], **params["logit"])
    gbm = models.fit_gbm(X["tr"], y["tr"], X["va"], y["va"], **params["gbm"])
    rf = models.fit_random_forest(X["tr"], y["tr"], n_estimators=100 if fast else 300, **params["rf"])
    mlp = models.fit_mlp(X["tr"], y["tr"], X["va"], y["va"], epochs=8 if fast else 40, **params["mlp"])
    ens = models.ensemble([gbm, rf, mlp])

    months = lambda d: pd.DatetimeIndex(sorted(d.issue_month.unique()))
    pd_va = {"logit": logit.predict(X["va"]), "ens": ens.predict(X["va"]), "sub": economics.subgrade_pd(tr, va)}
    pd_te = {"logit": logit.predict(X["te"]), "ens": ens.predict(X["te"]), "sub": economics.subgrade_pd(tr, te)}
    pd_va["hyb"] = timeseries.recalibrate_to_level(pd_va["ens"], va.issue_month, timeseries.sarimax_forecast(tr, months(va), macro))
    pd_te["hyb"] = timeseries.recalibrate_to_level(pd_te["ens"], te.issue_month,
                                                   timeseries.sarimax_forecast(pd.concat([tr, va]), months(te), macro))

    ret, w, ir = te.realized_return.to_numpy(), te.funded_amnt.to_numpy(), te.int_rate.to_numpy()
    out = {"test_year": test_year, "train_loans": len(tr), "test_loans": len(te), "test_default_rate": float(y["te"].mean())}
    for k, name in [("hyb", "Hybrid"), ("ens", "Ensemble"), ("logit", "Logistic"), ("sub", "Sub-grade")]:
        rule = economics.choose_rule(va, pd_va[k], rate)
        er = economics.ExpectedReturn().fit(pd_va[k], va)
        score = er(pd_te[k], ir) if rule == "expected return" else -pd_te[k]
        out[f"{name} AUC"] = float(roc_auc_score(y["te"], pd_te[k]))
        out[f"{name} return"] = economics.portfolio_return(ret, w, economics.top_share(score, rate))
        out[f"{name} rule"] = rule
        if k == "hyb":
            hyb_score = score
        if k == "sub":
            sub_score = score
    out["Fund everything return"] = economics.portfolio_return(ret, w, np.ones(len(te), bool))
    b = economics.bootstrap_difference(te, hyb_score, sub_score, rate, n_boot=200)
    out["Hybrid - Sub-grade"] = out["Hybrid return"] - out["Sub-grade return"]
    out["CI low"], out["CI high"] = b["ci_low"], b["ci_high"]
    return out
