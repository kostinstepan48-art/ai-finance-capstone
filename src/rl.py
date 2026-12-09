"""Reinforcement learning: a contextual bandit that decides, loan by loan, whether to fund.

A static rule ("fund the top 50% by score") quietly uses hindsight: it needs to know the whole
year's score distribution to find the cut-off. A real investor sees applications one at a
time and has a budget. The agent below:

  * models the return of a loan as linear in a context vector (PD, interest rate, ...),
  * keeps a Bayesian posterior over those coefficients and samples from it before each batch
    of decisions (Thompson sampling = built-in exploration),
  * funds a loan when its sampled expected return clears a threshold,
  * adjusts the threshold up or down to stay on its funding budget (pacing),
  * learns from the returns of the loans it funded (bandit feedback: no outcome for skipped loans).

Simplifying assumption, stated in the report: the outcome of a funded loan is revealed
immediately. In reality it arrives over 3 years, so the online-learning variant is optimistic;
the frozen variant (online=False) does not rely on it.
"""
from __future__ import annotations

import numpy as np

from . import config


def bandit_context(pd_: np.ndarray, int_rate: np.ndarray) -> np.ndarray:
    r = int_rate / 100.0
    return np.column_stack([np.ones_like(pd_), pd_, r, pd_ * r, pd_ ** 2])


class BayesLinearTS:
    def __init__(self, d: int, prior_precision=1.0, noise_var=1.0):
        self.A = prior_precision * np.eye(d)
        self.b = np.zeros(d)
        self.noise_var = noise_var

    def update(self, X, r):
        self.A += X.T @ X / self.noise_var
        self.b += X.T @ r / self.noise_var

    def mean(self):
        return np.linalg.solve(self.A, self.b)

    def sample(self, rng):
        cov = np.linalg.inv(self.A)
        return rng.multivariate_normal(self.mean(), (cov + cov.T) / 2)


def run_bandit(X_warm, r_warm, X, r, order, target_rate, batch=50, online=True, eta=0.5) -> np.ndarray:
    """Return a boolean funding mask over the test loans, processed in `order` (chronological)."""
    rng = np.random.default_rng(config.SEED)
    agent = BayesLinearTS(X.shape[1], noise_var=float(np.var(r_warm)))
    agent.update(X_warm, r_warm)
    warm_pred = X_warm @ agent.mean()
    tau = float(np.quantile(warm_pred, 1 - target_rate))   # cut-off from past data only
    scale = float(np.std(warm_pred))

    funded = np.zeros(len(X), bool)
    seen = n_funded = 0
    for start in range(0, len(order), batch):
        idx = order[start:start + batch]
        theta = agent.sample(rng)
        decide = X[idx] @ theta > tau
        funded[idx] = decide
        seen += len(idx)
        n_funded += int(decide.sum())
        if online and decide.any():
            agent.update(X[idx][decide], r[idx][decide])
        tau += eta * scale * (n_funded / seen - target_rate)   # over budget -> raise the bar
    return funded
