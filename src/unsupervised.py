"""Unsupervised learning: borrower segments (k-means) and unusual applications (isolation forest).

Both are fitted on the training years only and then used as extra features and as a
descriptive analysis (default rate and pricing by segment).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.metrics import silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from . import config

SEGMENT_FEATURES = [
    "fico", "dti", "annual_inc_log", "revol_util", "credit_hist_months",
    "loan_to_income", "emp_length_yrs", "inq_last_6mths", "open_acc",
]


class BorrowerSegmenter:
    def __init__(self, k_range=range(3, 9), sample=20_000):
        self.k_range = k_range
        self.sample = sample

    def fit(self, df: pd.DataFrame) -> "BorrowerSegmenter":
        self.scaler = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())])
        Z = self.scaler.fit_transform(df[SEGMENT_FEATURES])
        rng = np.random.default_rng(config.SEED)
        idx = rng.choice(len(Z), size=min(self.sample, len(Z)), replace=False)
        self.silhouettes = {}
        for k in self.k_range:
            km = KMeans(n_clusters=k, n_init=5, random_state=config.SEED).fit(Z[idx])
            self.silhouettes[k] = silhouette_score(Z[idx], km.labels_, sample_size=min(5000, len(idx)), random_state=config.SEED)
        self.k = max(self.silhouettes, key=self.silhouettes.get)
        self.kmeans = KMeans(n_clusters=self.k, n_init=10, random_state=config.SEED).fit(Z)
        self.iforest = IsolationForest(n_estimators=200, random_state=config.SEED).fit(Z)
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        Z = self.scaler.transform(df[SEGMENT_FEATURES])
        out = df.copy()
        out["segment"] = self.kmeans.predict(Z).astype(str)
        out["anomaly_score"] = -self.iforest.score_samples(Z)  # higher = more unusual
        return out

    @staticmethod
    def profile(df: pd.DataFrame) -> pd.DataFrame:
        return (
            df.groupby("segment")
            .agg(loans=("default", "size"), default_rate=("default", "mean"),
                 avg_int_rate=("int_rate", "mean"), avg_fico=("fico", "mean"),
                 avg_dti=("dti", "mean"), avg_return=("realized_return", "mean"))
            .sort_values("default_rate")
        )
