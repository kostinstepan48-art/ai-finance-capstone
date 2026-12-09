"""Supervised models of the probability of default (PD).

* Logistic regression  -> the industry-standard scorecard (benchmark)
* Gradient-boosted trees (LightGBM, or scikit-learn's HistGradientBoosting if LightGBM is unavailable)
* Random forest        -> second tree-based ensemble
* Neural network (PyTorch MLP)
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Callable

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

from . import config


@dataclass
class FittedModel:
    name: str
    predict: Callable[[np.ndarray], np.ndarray]  # matrix -> PD


def fit_logit(X, y, C=0.5) -> FittedModel:
    m = LogisticRegression(max_iter=3000, C=C)
    m.fit(X, y)
    return FittedModel("Logistic scorecard", lambda Z: m.predict_proba(Z)[:, 1])


def fit_gbm(X, y, Xv, yv, learning_rate=0.03, leaves=31, min_leaf=200) -> FittedModel:
    try:
        import lightgbm as lgb  # needs libomp on macOS (brew install libomp)

        m = lgb.LGBMClassifier(
            n_estimators=3000, learning_rate=learning_rate, num_leaves=leaves, min_child_samples=min_leaf,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=1.0,
            random_state=config.SEED, verbose=-1,
        )
        m.fit(X, y, eval_set=[(Xv, yv)], eval_metric="binary_logloss",
              callbacks=[lgb.early_stopping(100, verbose=False)])
        return FittedModel("LightGBM", lambda Z: m.predict_proba(Z)[:, 1])
    except (ImportError, OSError):
        m = HistGradientBoostingClassifier(
            max_iter=2000, learning_rate=learning_rate, max_leaf_nodes=leaves, min_samples_leaf=min_leaf,
            l2_regularization=1.0, early_stopping=True, validation_fraction=0.15,
            n_iter_no_change=50, random_state=config.SEED,
        )
        m.fit(X, y)
        return FittedModel("Gradient boosting", lambda Z: m.predict_proba(Z)[:, 1])


def fit_random_forest(X, y, min_leaf=100, n_estimators=300) -> FittedModel:
    m = RandomForestClassifier(n_estimators=n_estimators, min_samples_leaf=min_leaf, max_features="sqrt",
                               n_jobs=-1, random_state=config.SEED)
    m.fit(X, y)
    return FittedModel("Random forest", lambda Z: m.predict_proba(Z)[:, 1])


def fit_mlp(X, y, Xv, yv, epochs=40, batch_size=1024, lr=1e-3, patience=5, hidden=128, dropout=0.3) -> FittedModel:
    import torch
    from torch import nn

    torch.manual_seed(config.SEED)
    Xt, yt = torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)
    Xvt, yvt = torch.tensor(Xv, dtype=torch.float32), torch.tensor(yv, dtype=torch.float32)
    d = X.shape[1]
    net = nn.Sequential(
        nn.Linear(d, hidden), nn.BatchNorm1d(hidden), nn.ReLU(), nn.Dropout(dropout),
        nn.Linear(hidden, hidden // 2), nn.BatchNorm1d(hidden // 2), nn.ReLU(), nn.Dropout(dropout),
        nn.Linear(hidden // 2, 1),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    loss_fn = nn.BCEWithLogitsLoss()
    best, best_state, bad = np.inf, None, 0
    gen = torch.Generator().manual_seed(config.SEED)
    for _ in range(epochs):
        net.train()
        perm = torch.randperm(len(Xt), generator=gen)
        for i in range(0, len(Xt), batch_size):
            b = perm[i:i + batch_size]
            if len(b) < 2:
                continue
            opt.zero_grad()
            loss_fn(net(Xt[b]).squeeze(1), yt[b]).backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            vl = loss_fn(net(Xvt).squeeze(1), yvt).item()
        if vl < best - 1e-5:
            best, best_state, bad = vl, copy.deepcopy(net.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                break
    net.load_state_dict(best_state)
    net.eval()

    def predict(Z):
        with torch.no_grad():
            out = [torch.sigmoid(net(torch.tensor(Z[i:i + 8192], dtype=torch.float32))).squeeze(1).numpy()
                   for i in range(0, len(Z), 8192)]
        return np.concatenate(out)

    return FittedModel("Neural network (MLP)", predict)


def ensemble(models: list[FittedModel], name="Ensemble (GBM + RF + MLP)") -> FittedModel:
    return FittedModel(name, lambda Z: np.mean([m.predict(Z) for m in models], axis=0))


def classification_metrics(y, p) -> dict:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    auc = roc_auc_score(y, p)
    return {"AUC": auc, "Gini": 2 * auc - 1, "Brier": brier_score_loss(y, p), "LogLoss": log_loss(y, p),
            "Mean PD": float(p.mean()), "Actual default rate": float(np.mean(y))}


# --- Hyperparameter tuning ------------------------------------------------------
# Every candidate is trained on the training years and scored on the *later* validation year
# (log-loss), so the choice respects time order: a temporal hold-out, not shuffled K-fold.
GRIDS = {
    "logit": [{"C": c} for c in (0.05, 0.5, 5.0)],
    "gbm": [{"learning_rate": 0.03, "leaves": 31, "min_leaf": 200},
            {"learning_rate": 0.05, "leaves": 15, "min_leaf": 500},
            {"learning_rate": 0.03, "leaves": 63, "min_leaf": 200},
            {"learning_rate": 0.1, "leaves": 31, "min_leaf": 1000}],
    "rf": [{"min_leaf": 50}, {"min_leaf": 100}, {"min_leaf": 300}],
    "mlp": [{"hidden": 64, "dropout": 0.2}, {"hidden": 128, "dropout": 0.3}, {"hidden": 256, "dropout": 0.5}],
}


def tune(kind: str, X, y, Xv, yv, fast=False, **extra):
    """Grid search one model family on the validation year. Returns (best model, best params, table)."""
    fit = {"logit": lambda p: fit_logit(X, y, **p), "gbm": lambda p: fit_gbm(X, y, Xv, yv, **p),
           "rf": lambda p: fit_random_forest(X, y, n_estimators=100 if fast else 300, **p),
           "mlp": lambda p: fit_mlp(X, y, Xv, yv, **extra, **p)}[kind]
    rows, best = [], None
    for params in GRIDS[kind][:2] if fast else GRIDS[kind]:
        m = fit(params)
        ll = log_loss(yv, np.clip(m.predict(Xv), 1e-6, 1 - 1e-6))
        rows.append({"model": kind, **params, "val_logloss": ll, "val_AUC": roc_auc_score(yv, m.predict(Xv))})
        if best is None or ll < best[2]:
            best = (m, params, ll)
    return best[0], best[1], rows
