"""Turning model scores into investment decisions and measuring their economic value.

The investor funds the top-q share of applications by a score (higher = better).
Portfolio return = (all money received back - money lent) / money lent, over the life of the loans.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from . import config


def portfolio_return(ret: np.ndarray, w: np.ndarray, mask: np.ndarray) -> float:
    return float((ret[mask] * w[mask]).sum() / w[mask].sum()) if mask.any() else np.nan


def top_share(score: np.ndarray, rate: float, rng=None) -> np.ndarray:
    """Boolean mask of the top `rate` share by score (ties broken at random)."""
    n = len(score)
    k = max(1, int(round(rate * n)))
    if k >= n:
        return np.ones(n, bool)
    rng = rng or np.random.default_rng(config.SEED)
    s = score + rng.uniform(0, 1e-9, n)
    idx = np.argpartition(-s, k - 1)[:k]
    mask = np.zeros(n, bool)
    mask[idx] = True
    return mask


def _return_design(pd_: np.ndarray, int_rate: np.ndarray) -> np.ndarray:
    r = int_rate / 100.0
    return np.column_stack([pd_, r, pd_ * r, pd_ ** 2, r ** 2])


class ExpectedReturn:
    """Maps a PD source and the loan's interest rate to an expected realised return.

    Fitted on the validation year with that source's *out-of-sample* PDs, so it learns how
    the source's risk estimates translate into money under recent conditions (including any
    miscalibration of the PD). One mapping per PD source keeps the comparison fair.
    """

    def fit(self, pd_val: np.ndarray, val: pd.DataFrame) -> "ExpectedReturn":
        self.reg = LinearRegression().fit(_return_design(pd_val, val.int_rate.to_numpy()),
                                          val.realized_return.to_numpy())
        return self

    def __call__(self, pd_: np.ndarray, int_rate: np.ndarray) -> np.ndarray:
        return self.reg.predict(_return_design(pd_, int_rate))


def choose_rule(val: pd.DataFrame, pd_val: np.ndarray, rate: float) -> str:
    """Pick 'expected return' or 'lowest PD' ranking for one PD source, using validation data only.

    The return mapping is fitted on the first half of the validation year and the two rules are
    compared on the second half; judging it on the data it was fitted on would favour it unfairly.
    """
    first = (val.issue_d <= val.issue_d.median()).to_numpy()
    er = ExpectedReturn().fit(pd_val[first], val[first])
    v2, p2 = val[~first], pd_val[~first]
    ret, w = v2.realized_return.to_numpy(), v2.funded_amnt.to_numpy()
    by_er = portfolio_return(ret, w, top_share(er(p2, v2.int_rate.to_numpy()), rate))
    by_pd = portfolio_return(ret, w, top_share(-p2, rate))
    return "expected return" if by_er >= by_pd else "lowest PD"


def subgrade_pd(train: pd.DataFrame, other: pd.DataFrame) -> np.ndarray:
    """LendingClub's own risk view: the historical default rate of each sub-grade (benchmark)."""
    table = train.groupby("sub_grade")["default"].mean()
    return other["sub_grade"].map(table).fillna(train["default"].mean()).to_numpy()


def approval_curve(test: pd.DataFrame, scores: dict[str, np.ndarray], rates=config.APPROVAL_RATES) -> pd.DataFrame:
    ret, w, y = test.realized_return.to_numpy(), test.funded_amnt.to_numpy(), test.default.to_numpy()
    rows = []
    for name, s in scores.items():
        for q in rates:
            m = top_share(s, q)
            rows.append({"strategy": name, "approval_rate": q, "portfolio_return": portfolio_return(ret, w, m),
                         "default_rate": y[m].mean(), "loans": int(m.sum())})
    return pd.DataFrame(rows)


def fixed_rule_benchmarks(test: pd.DataFrame) -> pd.DataFrame:
    ret, w, y = test.realized_return.to_numpy(), test.funded_amnt.to_numpy(), test.default.to_numpy()
    rules = {"Fund everything": np.ones(len(test), bool),
             "Grades A-C only": test["sub_grade"].astype(str).str[0].isin(list("ABC")).to_numpy()}
    return pd.DataFrame([{"strategy": k, "approval_rate": m.mean(), "portfolio_return": portfolio_return(ret, w, m),
                          "default_rate": y[m].mean(), "loans": int(m.sum())} for k, m in rules.items()])


def bootstrap_difference(test: pd.DataFrame, score_a, score_b, rate=config.HEADLINE_RATE, n_boot=300) -> dict:
    """Bootstrap the test loans to get a confidence interval for return(A) - return(B)."""
    ret, w = test.realized_return.to_numpy(), test.funded_amnt.to_numpy()
    rng = np.random.default_rng(config.SEED)
    n, diffs = len(ret), []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        diffs.append(portfolio_return(ret[i], w[i], top_share(score_a[i], rate, rng))
                     - portfolio_return(ret[i], w[i], top_share(score_b[i], rate, rng)))
    diffs = np.array(diffs)
    return {"mean_diff": float(diffs.mean()), "ci_low": float(np.percentile(diffs, 2.5)),
            "ci_high": float(np.percentile(diffs, 97.5)), "p_value_one_sided": float((diffs <= 0).mean())}
