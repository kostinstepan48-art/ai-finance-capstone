"""Generative AI with Claude (Anthropic API).

1. Text features: read the borrower's free-text loan description (LendingClub collected it up
   to ~2014) and return structured signals (JSON validated by a Pydantic schema).
2. Explanations: turn the model's top reasons for a decline into a plain-English
   adverse-action notice, as consumer-credit rules require lenders to give.

Credentials: run `ant auth login` once, or set ANTHROPIC_API_KEY.
Results are cached in outputs/llm_cache.json so reruns cost nothing.
"""
from __future__ import annotations

import hashlib
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel

from . import config

CACHE_PATH = config.OUT_DIR / "llm_cache.json"
_lock = threading.Lock()


class DescFeatures(BaseModel):
    stated_purpose: Literal["debt_consolidation", "credit_card", "home", "business", "medical",
                            "education", "car", "other"]
    mentions_stable_job: bool
    mentions_financial_hardship: bool
    mentions_repayment_plan: bool
    mentions_other_debts: bool
    tone: Literal["confident", "neutral", "anxious"]
    clarity_score: int  # 1 (vague) to 5 (specific and coherent)


EXTRACT_SYSTEM = (
    "You read short loan descriptions written by borrowers on a peer-to-peer lending platform "
    "and record what the text says. Only record what is stated or clearly implied; when something "
    "is not mentioned, the flag is false. clarity_score runs from 1 (vague or incoherent) to 5 "
    "(specific and coherent)."
)

EXPLAIN_SYSTEM = (
    "You write adverse-action explanations for a consumer lender. Given the principal reasons a "
    "credit model gave for declining an application, write a short, polite notice in plain English "
    "for the applicant: one opening sentence, then the reasons as 2-3 bullet points, each saying "
    "what was found and, where it helps, what would improve it. Use only the reasons provided; never "
    "invent others. Never mention or imply race, sex, age, religion, national origin, marital status "
    "or location. Under 130 words."
)


def _client():
    import anthropic

    return anthropic.Anthropic()


def _load_cache() -> dict:
    return json.loads(CACHE_PATH.read_text()) if CACHE_PATH.exists() else {}


def _save_cache(cache: dict):
    config.OUT_DIR.mkdir(exist_ok=True)
    with _lock:
        CACHE_PATH.write_text(json.dumps(cache))


def _key(kind: str, text: str) -> str:
    return kind + ":" + hashlib.sha1(text.encode()).hexdigest()


def _call_with_errors(fn):
    import anthropic

    try:
        return fn()
    except anthropic.RateLimitError as e:
        print(f"  rate limited, skipping item: {e}")
    except anthropic.APIStatusError as e:
        print(f"  API error {e.status_code}, skipping item: {e.message}")
    except anthropic.APIConnectionError as e:
        print(f"  connection error, skipping item: {e}")
    return None


# --- 1. Text features ----------------------------------------------------------
def extract_features(texts: list[str]) -> list[dict | None]:
    client, cache = _client(), _load_cache()

    def one(text: str):
        k = _key("desc", text)
        if k in cache:
            return cache[k]

        def call():
            resp = client.messages.parse(
                model=config.LLM_MODEL, max_tokens=8000, system=EXTRACT_SYSTEM,
                messages=[{"role": "user", "content": f"<description>\n{text}\n</description>"}],
                output_format=DescFeatures,
            )
            if resp.stop_reason == "refusal" or resp.parsed_output is None:
                return None
            return resp.parsed_output.model_dump()

        out = _call_with_errors(call)
        if out is not None:
            with _lock:
                cache[k] = out
        return out

    with ThreadPoolExecutor(config.LLM_MAX_WORKERS) as ex:
        results = list(ex.map(one, texts))
    _save_cache(cache)
    return results


def encode_text_features(rows: list[dict | None]) -> pd.DataFrame:
    df = pd.DataFrame([r or {} for r in rows])
    df["llm_ok"] = [r is not None for r in rows]
    flags = ["mentions_stable_job", "mentions_financial_hardship", "mentions_repayment_plan", "mentions_other_debts"]
    out = pd.DataFrame(index=df.index)
    for f in flags:
        out[f] = df.get(f, pd.Series(False, index=df.index)).fillna(False).astype(float)
    out["clarity_score"] = pd.to_numeric(df.get("clarity_score"), errors="coerce").fillna(3)
    out["tone_anxious"] = (df.get("tone") == "anxious").astype(float)
    out["tone_confident"] = (df.get("tone") == "confident").astype(float)
    return out


def text_feature_study(df: pd.DataFrame, X_struct: np.ndarray, sample: int) -> dict:
    """Does the LLM's reading of the description add predictive power on top of the structured data?

    5-fold cross-validated AUC of a logistic model with and without the text features, on
    loans that have a description (2009-2014).
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_score

    has = (df["desc"].str.len() >= 20).to_numpy()
    idx = np.flatnonzero(has)
    if len(idx) < 200:
        return {"note": f"only {len(idx)} loans with a description; study skipped"}
    rng = np.random.default_rng(config.SEED)
    idx = rng.choice(idx, size=min(sample, len(idx)), replace=False)
    texts = df["desc"].iloc[idx].tolist()
    print(f"  extracting text features for {len(texts)} descriptions with {config.LLM_MODEL} ...")
    T = encode_text_features(extract_features(texts)).to_numpy()
    y = df["default"].to_numpy()[idx]
    Xs = X_struct[idx]
    cv = StratifiedKFold(5, shuffle=True, random_state=config.SEED)
    lr = LogisticRegression(max_iter=3000, C=0.5)
    base = cross_val_score(lr, Xs, y, cv=cv, scoring="roc_auc")
    plus = cross_val_score(lr, np.hstack([Xs, T]), y, cv=cv, scoring="roc_auc")
    return {"loans": int(len(idx)), "auc_structured": float(base.mean()), "auc_structured_plus_text": float(plus.mean()),
            "auc_gain": float(plus.mean() - base.mean()), "auc_gain_by_fold": (plus - base).round(4).tolist()}


# --- 2. Explanations -------------------------------------------------------------
def explain_declines(cases: list[dict]) -> list[str | None]:
    """cases: [{"pd": float, "reasons": [(label, applicant_value, typical_value), ...]}]"""
    client, cache = _client(), _load_cache()

    def one(case):
        reasons = "\n".join(f"- {lab}: applicant {a}, typical approved applicant {t}" for lab, a, t in case["reasons"])
        prompt = f"Estimated probability of default: {case['pd']:.1%}\nPrincipal reasons:\n{reasons}"
        k = _key("explain", prompt)
        if k in cache:
            return cache[k]

        def call():
            resp = client.messages.create(
                model=config.LLM_MODEL, max_tokens=8000, system=EXPLAIN_SYSTEM,
                messages=[{"role": "user", "content": prompt}],
            )
            if resp.stop_reason == "refusal":
                return None
            return "".join(b.text for b in resp.content if b.type == "text").strip()

        out = _call_with_errors(call)
        if out is not None:
            with _lock:
                cache[k] = out
        return out

    with ThreadPoolExecutor(config.LLM_MAX_WORKERS) as ex:
        results = list(ex.map(one, cases))
    _save_cache(cache)
    return results


# Features a lender may cite as reasons. addr_state is left out on purpose: location can act
# as a proxy for protected characteristics, so it is never given as a reason for a decline.
REASON_LABELS = {
    "fico": "Credit score (FICO)", "dti": "Debt-to-income ratio (%)", "revol_util": "Revolving credit used (%)",
    "inq_last_6mths": "Credit enquiries in last 6 months", "annual_inc_log": "Annual income",
    "loan_to_income": "Loan size relative to income", "payment_to_income": "Monthly payment relative to income",
    "delinq_2yrs": "Late payments (30+ days) in last 2 years", "pub_rec": "Derogatory public records",
    "pub_rec_bankruptcies": "Bankruptcies on record", "credit_hist_months": "Length of credit history (months)",
    "emp_length_yrs": "Years in current job", "open_acc": "Open credit lines", "total_acc": "Total credit lines",
    "mort_acc": "Mortgage accounts", "revol_bal_log": "Revolving balance", "home_ownership": "Home ownership status",
    "verification_status": "Income verification", "loan_amnt": "Loan amount requested",
}


def _fmt(feature, v):
    if isinstance(v, str):
        return v
    if pd.isna(v):
        return "not reported"
    if feature in ("annual_inc_log", "revol_bal_log"):
        return f"${np.expm1(v):,.0f}"
    if feature in ("loan_to_income", "payment_to_income"):
        return f"{v:.0%}"
    return f"{v:,.1f}" if abs(v) < 100 else f"{v:,.0f}"


def top_reasons(predict_raw, row: pd.DataFrame, reference: pd.Series, k=3) -> list[tuple]:
    """Leave-one-feature-at-typical-value: how much would PD fall if this feature were typical?"""
    base = float(predict_raw(row)[0])
    effects = {}
    for f in REASON_LABELS:
        alt = row.copy()
        alt[f] = reference[f]
        effects[f] = base - float(predict_raw(alt)[0])
    best = [f for f, d in sorted(effects.items(), key=lambda kv: -kv[1]) if d > 0][:k]
    return [(REASON_LABELS[f], _fmt(f, row[f].iloc[0]), _fmt(f, reference[f])) for f in best]
