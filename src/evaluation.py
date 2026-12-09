"""Financial risk metrics and error analysis for the loan portfolios.

A loan portfolio is buy-and-hold: each monthly *vintage* (loans issued in one month) is a separate
investment whose return is known once its loans mature. The risk metrics below treat the 12 test
vintages as 12 investment periods:

* excess return  = portfolio return over life - return of a risk-free loan with the same
                   36-month amortisation at the 3-year Treasury yield (data.riskfree_return)
* vintage Sharpe = mean excess return / standard deviation of excess return across vintages
* worst vintage  = lowest excess return of any month (a drawdown analogue for buy-and-hold)
* loss rate      = principal lost on defaulted loans / money lent

Turnover is not meaningful here (loans are held to maturity and cannot be traded), and the
transaction cost is the 1% servicing fee already deducted from every return.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from . import economics


def vintage_metrics(test: pd.DataFrame, mask: np.ndarray, rf: np.ndarray) -> dict:
    """Risk and return of the funded loans, vintage by vintage."""
    d = test.loc[mask, ["issue_month", "realized_return", "gross_return", "funded_amnt", "total_pymnt", "default"]].copy()
    d["rf"] = rf[mask]
    d["w_ret"] = d.realized_return * d.funded_amnt
    d["w_rf"] = d.rf * d.funded_amnt
    g = d.groupby("issue_month").agg(w_ret=("w_ret", "sum"), w_rf=("w_rf", "sum"), w=("funded_amnt", "sum"))
    excess = (g.w_ret - g.w_rf) / g.w
    lost = (d.funded_amnt - d.total_pymnt).clip(lower=0)[d.default == 1].sum()
    return {
        "net_return": float(d.w_ret.sum() / d.funded_amnt.sum()),
        "gross_return": float((d.gross_return * d.funded_amnt).sum() / d.funded_amnt.sum()),
        "riskfree_return": float(d.w_rf.sum() / d.funded_amnt.sum()),
        "excess_return": float(excess.mean()),
        "vintage_sd": float(excess.std(ddof=1)),
        "vintage_sharpe": float(excess.mean() / excess.std(ddof=1)) if excess.std(ddof=1) > 0 else np.nan,
        "worst_vintage_excess": float(excess.min()),
        "default_rate": float(d["default"].mean()),
        "loss_rate": float(lost / d.funded_amnt.sum()),
        "loans": int(mask.sum()),
    }


def risk_table(test: pd.DataFrame, scores: dict[str, np.ndarray], rate: float, rf: np.ndarray,
               fixed: dict[str, np.ndarray] | None = None) -> pd.DataFrame:
    rows = {name: vintage_metrics(test, economics.top_share(s, rate), rf) for name, s in scores.items()}
    for name, m in (fixed or {}).items():
        rows[name] = vintage_metrics(test, m, rf)
    return pd.DataFrame(rows).T


def vintage_wins(test: pd.DataFrame, score_a, score_b, rate: float) -> pd.DataFrame:
    """Return of strategy A and B in each monthly vintage (robustness across time)."""
    ma, mb = economics.top_share(score_a, rate), economics.top_share(score_b, rate)
    ret, w = test.realized_return.to_numpy(), test.funded_amnt.to_numpy()
    rows = []
    for month, idx in test.groupby("issue_month").indices.items():
        rows.append({"issue_month": month,
                     "A": economics.portfolio_return(ret[idx], w[idx], ma[idx]),
                     "B": economics.portfolio_return(ret[idx], w[idx], mb[idx])})
    out = pd.DataFrame(rows)
    out["A_minus_B"] = out.A - out.B
    return out


def calibration_table(y: np.ndarray, preds: dict[str, np.ndarray], bins=10) -> pd.DataFrame:
    """Predicted vs actual default rate by decile of predicted PD."""
    rows = []
    for name, p in preds.items():
        dec = pd.qcut(pd.Series(p).rank(method="first"), bins, labels=False)
        for k, idx in pd.Series(range(len(p))).groupby(dec).groups.items():
            idx = np.asarray(idx)
            rows.append({"model": name, "decile": int(k) + 1, "mean_pd": float(p[idx].mean()), "actual": float(y[idx].mean())})
    return pd.DataFrame(rows)


def auc_within_groups(df: pd.DataFrame, y: np.ndarray, preds: dict[str, np.ndarray], col: str, min_n=2000) -> pd.DataFrame:
    """AUC inside each group (e.g. each LendingClub grade): can the model rank risk *within* a grade?"""
    rows = []
    for g, idx in df.groupby(col).indices.items():
        if len(idx) < min_n or y[idx].std() == 0:
            continue
        r = {col: g, "loans": len(idx), "default_rate": float(y[idx].mean())}
        r.update({name: float(roc_auc_score(y[idx], p[idx])) for name, p in preds.items()})
        rows.append(r)
    return pd.DataFrame(rows)


def permutation_importance(predict_raw, df: pd.DataFrame, y: np.ndarray, features: list[str],
                           n=30000, seed=42) -> pd.DataFrame:
    """Drop in AUC when one raw input is shuffled (model-agnostic, works on the whole ensemble)."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(df), min(n, len(df)), replace=False)
    base_df, yy = df.iloc[idx].reset_index(drop=True), y[idx]
    base = roc_auc_score(yy, predict_raw(base_df))
    rows = []
    for f in features:
        d = base_df.copy()
        d[f] = rng.permutation(d[f].to_numpy())
        rows.append({"feature": f, "auc_drop": base - roc_auc_score(yy, predict_raw(d))})
    return pd.DataFrame(rows).sort_values("auc_drop", ascending=False).reset_index(drop=True)


def psi(train: pd.Series, test: pd.Series, bins=10) -> float:
    """Population stability index: how far a feature's distribution moved between two periods.
    Rule of thumb: < 0.1 stable, 0.1-0.25 moderate shift, > 0.25 large shift."""
    a, b = train.dropna().to_numpy(), test.dropna().to_numpy()
    edges = np.unique(np.quantile(a, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    pa = np.histogram(a, edges)[0] / len(a) + 1e-6
    pb = np.histogram(b, edges)[0] / len(b) + 1e-6
    return float(((pb - pa) * np.log(pb / pa)).sum())
