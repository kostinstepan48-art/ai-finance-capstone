"""AI for consumer-loan investing on LendingClub data: the full capstone pipeline.

Usage:
    python run_pipeline.py --data data/accepted_2007_to_2018Q4.csv.gz              # everything
    python run_pipeline.py --data data/accepted_2007_to_2018Q4.csv.gz --no-llm     # skip the Claude steps
    python run_pipeline.py --data data/synthetic_loans.csv --fast --no-llm --no-walkforward   # smoke test

Every table and figure in the manuscript is written to outputs/ by this script
(tables in outputs/summary.md and outputs/*.csv, figures in outputs/fig*.png).
"""
from __future__ import annotations

import argparse
import json
import time
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config, data, economics, evaluation, models, rl, timeseries
from src.features import make_preprocessor
from src.unsupervised import BorrowerSegmenter

warnings.filterwarnings("ignore", category=FutureWarning)

# Fixed colour per strategy (same in every figure); categorical palette, fixed order.
COLORS = {"Hybrid": "#257de0", "LendingClub sub-grade": "#f47230", "Logistic scorecard": "#00b894",
          "Ensemble": "#f2a600"}
INK, INK2, GRID = "#191919", "#666666", "#e5e5e5"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "legend.frameon": False})


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def color_of(name: str) -> str:
    return next((c for k, c in COLORS.items() if name.startswith(k)), INK2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="LendingClub accepted-loans CSV (.csv or .csv.gz)")
    ap.add_argument("--nrows", type=int, default=None, help="read only the first N rows (debugging)")
    ap.add_argument("--no-llm", action="store_true", help="skip the generative-AI steps")
    ap.add_argument("--llm-sample", type=int, default=300, help="loan descriptions sent to the LLM")
    ap.add_argument("--n-explanations", type=int, default=10)
    ap.add_argument("--boot", type=int, default=300, help="bootstrap resamples")
    ap.add_argument("--no-walkforward", action="store_true", help="skip the 2013 and 2014 walk-forward folds")
    ap.add_argument("--fast", action="store_true", help="smaller models and grids for a quick test")
    args = ap.parse_args()
    out = config.OUT_DIR
    out.mkdir(exist_ok=True)
    results: dict = {}
    q = config.HEADLINE_RATE

    # 1. Data ------------------------------------------------------------------
    log("Loading loans ...")
    df = data.load_loans(args.data, nrows=args.nrows)
    macro = data.load_macro()
    df = data.add_macro(df, macro)
    tr, va, te = data.time_split(df)
    log(f"train {len(tr):,} | validation {len(va):,} | test {len(te):,} loans")
    results["sample"] = {"train": len(tr), "validation": len(va), "test": len(te),
                         "default_rate": {"train": tr.default.mean(), "validation": va.default.mean(), "test": te.default.mean()},
                         "missing_share": df[data.NUMERIC_FEATURES].isna().mean().sort_values(ascending=False).head(6).to_dict()}

    # 2. Unsupervised: segments and anomaly score -------------------------------
    log("Unsupervised learning: borrower segments and anomaly scores ...")
    seg = BorrowerSegmenter(k_range=range(3, 6) if args.fast else range(3, 9)).fit(tr)
    tr, va, te = seg.transform(tr), seg.transform(va), seg.transform(te)
    profile = BorrowerSegmenter.profile(tr)
    profile.to_csv(out / "segments_profile.csv")
    results["segments"] = {"k": seg.k, "silhouette": seg.silhouettes}

    # 3. Features ----------------------------------------------------------------
    numeric = data.NUMERIC_FEATURES + ["anomaly_score"] + (data.MACRO_FEATURES if macro is not None else [])
    categorical = data.CATEGORICAL_FEATURES + ["segment"]
    pre = make_preprocessor(numeric, categorical).fit(tr)
    X = {k: pre.transform(d).astype(np.float32) for k, d in [("tr", tr), ("va", va), ("te", te)]}
    y = {"tr": tr.default.to_numpy(), "va": va.default.to_numpy(), "te": te.default.to_numpy()}
    log(f"{X['tr'].shape[1]} model inputs after encoding")

    # 4. Supervised models, tuned on the 2014 validation year ----------------------
    params, tuning = {}, []
    trained = {}
    for kind, label in [("logit", "logistic scorecard"), ("gbm", "gradient boosting"),
                        ("rf", "random forest"), ("mlp", "neural network")]:
        log(f"Tuning {label} ...")
        extra = {"epochs": 8 if args.fast else 40} if kind == "mlp" else {}
        trained[kind], params[kind], rows = models.tune(kind, X["tr"], y["tr"], X["va"], y["va"], fast=args.fast, **extra)
        tuning += rows
    pd.DataFrame(tuning).to_csv(out / "tuning.csv", index=False)
    results["hyperparameters"] = params
    logit, gbm, rf, mlp = trained["logit"], trained["gbm"], trained["rf"], trained["mlp"]
    ens = models.ensemble([gbm, rf, mlp])
    all_models = [logit, gbm, rf, mlp, ens]

    pd_te = {m.name: m.predict(X["te"]) for m in all_models}
    pd_va = {m.name: m.predict(X["va"]) for m in all_models}
    pd_te["LendingClub sub-grade"] = economics.subgrade_pd(tr, te)
    pd_va["LendingClub sub-grade"] = economics.subgrade_pd(tr, va)

    # Hybrid (proposed model): SARIMAX forecasts each month's default level, the ensemble ranks loans
    # within it. Validation PDs use a forecast from 2009-2013 only; test PDs one from 2009-2014 only.
    HYB = "Hybrid (ensemble + time-series level)"
    months = lambda d: pd.DatetimeIndex(sorted(d.issue_month.unique()))
    level_va = timeseries.sarimax_forecast(tr, months(va), macro)
    level_te = timeseries.sarimax_forecast(pd.concat([tr, va]), months(te), macro)
    pd_va[HYB] = timeseries.recalibrate_to_level(pd_va[ens.name], va.issue_month, level_va)
    pd_te[HYB] = timeseries.recalibrate_to_level(pd_te[ens.name], te.issue_month, level_te)
    results["hybrid_level_forecast"] = {"validation_mean": float(level_va.mean()), "test_mean": float(level_te.mean())}

    metrics = pd.DataFrame({k: models.classification_metrics(y["te"], v) for k, v in pd_te.items()}).T
    metrics.to_csv(out / "model_metrics_test.csv")
    log("Test-set accuracy of default predictions:\n" + metrics.round(4).to_string())
    stability = timeseries.stability_by_quarter(te, pd_te[HYB])
    stability.to_csv(out / "stability_by_quarter.csv", index=False)

    # 5. Economic value -----------------------------------------------------------
    log("Economic evaluation ...")
    ir = te.int_rate.to_numpy()
    benchmarks = {"LendingClub sub-grade", logit.name}
    sources = ["LendingClub sub-grade", logit.name, gbm.name, rf.name, mlp.name, ens.name, HYB]

    # Every PD source gets both ranking rules; the rule it is judged on is picked on validation.
    all_scores, scores, chosen = {}, {}, {}
    for src in sources:
        er = economics.ExpectedReturn().fit(pd_va[src], va)
        chosen[src] = economics.choose_rule(va, pd_va[src], q)
        both = {"expected return": er(pd_te[src], ir), "lowest PD": -pd_te[src]}
        for rule, s in both.items():
            all_scores[f"{src} | {rule}"] = s
        tag = "benchmark, " if src in benchmarks else ""
        scores[f"{src} ({tag}{chosen[src]})"] = both[chosen[src]]
    label = {src: next(k for k in scores if k.startswith(src + " (")) for src in sources}
    hyb, ensl, sub, lr = label[HYB], label[ens.name], label["LendingClub sub-grade"], label[logit.name]

    curve = economics.approval_curve(te, scores)
    curve_all = economics.approval_curve(te, all_scores)
    rules = economics.fixed_rule_benchmarks(te)
    curve.to_csv(out / "approval_curve.csv", index=False)
    curve_all.to_csv(out / "approval_curve_both_rules.csv", index=False)
    rules.to_csv(out / "fixed_rule_benchmarks.csv", index=False)

    at_q = curve[curve.approval_rate == q].set_index("strategy")["portfolio_return"]
    boot = {
        "hybrid_vs_subgrade": economics.bootstrap_difference(te, scores[hyb], scores[sub], q, args.boot),
        "hybrid_vs_logit": economics.bootstrap_difference(te, scores[hyb], scores[lr], q, args.boot),
        "hybrid_vs_ensemble": economics.bootstrap_difference(te, scores[hyb], scores[ensl], q, args.boot),
        "ensemble_vs_subgrade": economics.bootstrap_difference(te, scores[ensl], scores[sub], q, args.boot),
    }
    uplift = at_q[hyb] - at_q[sub]
    results["economics"] = {
        "headline_approval_rate": q,
        "rule_chosen_on_validation": chosen,
        "return_at_headline": at_q.to_dict(),
        "fixed_rules": rules.set_index("strategy")[["approval_rate", "portfolio_return"]].to_dict("index"),
        "bootstrap": boot,
        "uplift_vs_subgrade": float(uplift),
        "uplift_vs_logit": float(at_q[hyb] - at_q[lr]),
        "uplift_vs_ensemble": float(at_q[hyb] - at_q[ensl]),
        "value_per_capital": float(uplift * config.CAPITAL),
    }

    # Robustness 1: every source on the SAME ranking rule, both ways.
    at_q_all = curve_all[curve_all.approval_rate == q].set_index("strategy")["portfolio_return"]
    robust = {}
    for rule in ["expected return", "lowest PD"]:
        h_, e_, s_, l_ = (at_q_all[f"{x} | {rule}"] for x in (HYB, ens.name, "LendingClub sub-grade", logit.name))
        robust[rule] = {"Hybrid": h_, "Ensemble": e_, "LendingClub sub-grade": s_, "Logistic scorecard": l_,
                        "Hybrid - sub-grade": h_ - s_, "Hybrid - logistic": h_ - l_}
    pd.DataFrame(robust).to_csv(out / "robustness_same_rule.csv")
    # Robustness 2: grades A-C rule vs the hybrid funding exactly the same share of loans
    ac = te["sub_grade"].astype(str).str[0].isin(list("ABC")).to_numpy()
    ret_, w_ = te.realized_return.to_numpy(), te.funded_amnt.to_numpy()
    robust["grades_A_to_C"] = {"share": float(ac.mean()), "grades_A_to_C": economics.portfolio_return(ret_, w_, ac),
                               "hybrid_same_share": economics.portfolio_return(ret_, w_, economics.top_share(scores[hyb], ac.mean()))}
    # Robustness 3: month by month (12 test vintages)
    vw = evaluation.vintage_wins(te, scores[hyb], scores[sub], q)
    vw.to_csv(out / "vintage_hybrid_vs_subgrade.csv", index=False)
    robust["vintages_won"] = int((vw.A_minus_B > 0).sum())
    robust["vintages"] = int(len(vw))
    results["robustness"] = robust

    # Risk-adjusted metrics against the Treasury benchmark (net of the 1% servicing fee)
    rf_te = data.riskfree_return(te["gs3"].to_numpy()) if "gs3" in te else np.zeros(len(te))
    risk = evaluation.risk_table(
        te, {"Hybrid": scores[hyb], "Ensemble": scores[ensl], "LendingClub sub-grade": scores[sub],
             "Logistic scorecard": scores[lr]}, q, rf_te,
        fixed={"Fund everything": np.ones(len(te), bool), "Grades A-C only": ac})
    risk.to_csv(out / "risk_metrics.csv")
    results["risk_metrics"] = risk.to_dict("index")
    log("Risk-adjusted performance at 50% approval:\n" + risk.round(4).to_string())
    log(f"Hybrid {at_q[hyb]:.2%} vs sub-grade {at_q[sub]:.2%} -> {uplift:+.2%} "
        f"(95% CI {boot['hybrid_vs_subgrade']['ci_low']:.2%} to {boot['hybrid_vs_subgrade']['ci_high']:.2%}), "
        f"${uplift * config.CAPITAL:,.0f} per ${config.CAPITAL / 1e6:.0f}m; won {robust['vintages_won']}/{robust['vintages']} vintages")

    # 6. Error analysis and interpretability ---------------------------------------
    log("Error analysis: calibration, within-grade ranking, feature importance, drift ...")
    calib = evaluation.calibration_table(y["te"], {"Ensemble": pd_te[ens.name], "Hybrid": pd_te[HYB]})
    calib.to_csv(out / "calibration.csv", index=False)
    te_grade = te.assign(grade=te.sub_grade.astype(str).str[0])
    within = evaluation.auc_within_groups(te_grade, y["te"], {"Hybrid": pd_te[HYB], "LendingClub sub-grade": pd_te["LendingClub sub-grade"],
                                                             "Logistic scorecard": pd_te[logit.name]}, "grade")
    within.to_csv(out / "auc_within_grade.csv", index=False)
    by_purpose = evaluation.auc_within_groups(te, y["te"], {"Hybrid": pd_te[HYB], "LendingClub sub-grade": pd_te["LendingClub sub-grade"]}, "purpose")
    by_purpose.to_csv(out / "auc_by_purpose.csv", index=False)
    predict_raw = lambda d: ens.predict(pre.transform(seg.transform(d)).astype(np.float32))
    imp_feats = [f for f in data.NUMERIC_FEATURES + data.CATEGORICAL_FEATURES if f in te]
    importance = evaluation.permutation_importance(predict_raw, te, y["te"], imp_feats, n=10000 if args.fast else 30000)
    importance.to_csv(out / "feature_importance.csv", index=False)
    drift = pd.DataFrame([{"feature": f, "PSI_train_vs_test": evaluation.psi(tr[f], te[f])}
                          for f in data.NUMERIC_FEATURES]).sort_values("PSI_train_vs_test", ascending=False)
    drift.to_csv(out / "feature_drift_psi.csv", index=False)

    # 7. Reinforcement learning ---------------------------------------------------
    log("Reinforcement learning: contextual bandit with a funding budget ...")
    Xc_va = rl.bandit_context(pd_va[HYB], va.int_rate.to_numpy())
    Xc_te = rl.bandit_context(pd_te[HYB], ir)
    rng = np.random.default_rng(config.SEED)
    order = np.lexsort((rng.random(len(te)), te.issue_d.to_numpy()))   # chronological, random within month
    rl_rows = []
    for variant, online in [("Bandit, learns online", True), ("Bandit, frozen", False)]:
        mask = rl.run_bandit(Xc_va, va.realized_return.to_numpy(), Xc_te, ret_, order, q, online=online)
        rate = mask.mean()
        rl_rows.append({"policy": variant, "funded_share": rate,
                        "portfolio_return": economics.portfolio_return(ret_, w_, mask),
                        "static_hybrid_same_share": economics.portfolio_return(ret_, w_, economics.top_share(scores[hyb], rate))})
    rl_table = pd.DataFrame(rl_rows)
    rl_table.to_csv(out / "rl_results.csv", index=False)
    results["rl"] = rl_table.to_dict("records")
    log("\n" + rl_table.round(4).to_string(index=False))

    # 8. Time series --------------------------------------------------------------
    log("Time series: forecasting 2015 vintage default rates ...")
    hist = pd.concat([tr, va])
    vint, mae = timeseries.forecast_vintages(hist, te, pd_te[ens.name], macro)
    vint.to_csv(out / "vintage_forecasts.csv")
    results["timeseries_mae"] = mae
    log(f"MAE of vintage default-rate forecasts: {mae}")

    # 9. Walk-forward validation in other years -------------------------------------
    wf = None
    if not args.no_walkforward:
        from src import walkforward

        rows = []
        for year in (2013, 2014):
            log(f"Walk-forward fold: test year {year} ...")
            rows.append(walkforward.run_fold(df, macro, year, params, q, fast=args.fast))
        rows.append({"test_year": 2015, "train_loans": len(tr), "test_loans": len(te), "test_default_rate": float(y["te"].mean()),
                     "Hybrid AUC": metrics.loc[HYB, "AUC"], "Hybrid return": at_q[hyb], "Hybrid rule": chosen[HYB],
                     "Ensemble AUC": metrics.loc[ens.name, "AUC"], "Ensemble return": at_q[ensl], "Ensemble rule": chosen[ens.name],
                     "Logistic AUC": metrics.loc[logit.name, "AUC"], "Logistic return": at_q[lr], "Logistic rule": chosen[logit.name],
                     "Sub-grade AUC": metrics.loc["LendingClub sub-grade", "AUC"], "Sub-grade return": at_q[sub],
                     "Sub-grade rule": chosen["LendingClub sub-grade"],
                     "Fund everything return": economics.portfolio_return(ret_, w_, np.ones(len(te), bool)),
                     "Hybrid - Sub-grade": uplift, "CI low": boot["hybrid_vs_subgrade"]["ci_low"],
                     "CI high": boot["hybrid_vs_subgrade"]["ci_high"]})
        wf = pd.DataFrame(rows)
        wf.to_csv(out / "walk_forward.csv", index=False)
        results["walk_forward"] = wf.to_dict("records")
        log("\n" + wf[["test_year", "Hybrid AUC", "Sub-grade AUC", "Hybrid return", "Sub-grade return",
                       "Hybrid - Sub-grade", "CI low", "CI high"]].round(4).to_string(index=False))

    # 10. Generative AI -----------------------------------------------------------
    if not args.no_llm:
        from src import genai

        log("Generative AI: text features from loan descriptions ...")
        X_hist = np.vstack([X["tr"], X["va"]])
        results["genai_text_study"] = genai.text_feature_study(hist.reset_index(drop=True), X_hist, args.llm_sample)
        log(f"  {results['genai_text_study']}")

        log("Generative AI: adverse-action explanations for declined applicants ...")
        paid = tr[tr.default == 0]
        reference = pd.concat([paid[[f for f in genai.REASON_LABELS if f in data.NUMERIC_FEATURES]].median(),
                               paid[[f for f in genai.REASON_LABELS if f in data.CATEGORICAL_FEATURES]].mode().iloc[0]])
        declined = np.argsort(scores[hyb])[: args.n_explanations]
        cases = [{"pd": float(pd_te[HYB][i]), "reasons": genai.top_reasons(predict_raw, te.iloc[[i]], reference)}
                 for i in declined]
        texts = genai.explain_declines(cases)
        with open(out / "explanations.md", "w") as f:
            f.write("# Example adverse-action explanations (generated)\n\n")
            for c, t in zip(cases, texts):
                f.write(f"## Applicant with PD {c['pd']:.1%}\n\nModel reasons: {c['reasons']}\n\n{t}\n\n")

    # 11. Figures and summary ------------------------------------------------------
    make_figures(curve, rules, vint, calib, importance, wf, vw, label, out)
    (out / "results.json").write_text(json.dumps(results, indent=2, default=float))
    write_summary(results, metrics, profile, stability, curve, risk, within, drift, importance, wf, out)
    log(f"Done. See {out.relative_to(config.ROOT)}/summary.md")


# ---------------------------------------------------------------------------------
def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def make_figures(curve, rules, vint, calib, importance, wf, vw, label, out):
    # Fig 1: return vs approval rate, the four main strategies + fixed rules
    show = {label[k]: n for k, n in [("Hybrid (ensemble + time-series level)", "Hybrid"),
                                     ("Ensemble (GBM + RF + MLP)", "Ensemble"),
                                     ("Logistic scorecard", "Logistic scorecard"),
                                     ("LendingClub sub-grade", "LendingClub sub-grade")] if k in label}
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for full, short in show.items():
        g = curve[curve.strategy == full]
        rule = full.split("(")[-1].rstrip(")").replace("benchmark, ", "")
        ax.plot(g.approval_rate * 100, g.portfolio_return * 100, lw=2, marker="o", ms=4,
                color=color_of(short), label=f"{short} ({rule})")
    for _, r in rules.iterrows():
        ax.scatter(r.approval_rate * 100, r.portfolio_return * 100, marker="D", s=30, color=INK2, zorder=3)
        ax.annotate(r.strategy, (r.approval_rate * 100, r.portfolio_return * 100), fontsize=8, color=INK2,
                    xytext=(-4, -12), textcoords="offset points", ha="right")
    ax.set_xlabel("Share of 2015 applications funded (%)")
    ax.set_ylabel("Portfolio return over loan life, net of fees (%)")
    ax.legend(fontsize=7.5, loc="lower left")
    _save(fig, out / "fig1_approval_curve.png")

    # Fig 2: vintage default-rate forecasts
    fig, ax = plt.subplots(figsize=(7, 3.4))
    styles = {"actual": (INK, "-", "o", "Actual"), "sarimax": ("#257de0", "-", None, "SARIMAX (used by hybrid)"),
              "naive": (INK2, "--", None, "Naive (last 12 months)"), "ml_bottom_up": ("#f2a600", "-", None, "Ensemble average PD")}
    for c, (col, ls, mk, name) in styles.items():
        ax.plot(vint.index, vint[c] * 100, color=col, ls=ls, marker=mk, ms=4, lw=2, label=name)
    ax.set_ylabel("Default rate of monthly vintage (%)")
    ax.legend(fontsize=7.5, ncol=2, loc="lower left")
    _save(fig, out / "fig2_vintage_forecasts.png")

    # Fig 3: calibration (predicted vs actual by decile)
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    for name in ["Ensemble", "Hybrid"]:
        g = calib[calib.model == name]
        ax.plot(g.mean_pd * 100, g.actual * 100, marker="o", ms=5, lw=2, color=color_of(name), label=name)
    lim = calib[["mean_pd", "actual"]].max().max() * 105
    ax.plot([0, lim], [0, lim], color=INK2, ls="--", lw=1, label="Perfect calibration")
    ax.set_xlabel("Predicted default rate, decile mean (%)")
    ax.set_ylabel("Actual default rate (%)")
    ax.legend(fontsize=7.5)
    _save(fig, out / "fig3_calibration.png")

    # Fig 4: permutation importance (top 12)
    top = importance.head(12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    ax.barh(top.feature, top.auc_drop, color="#257de0", height=0.6)
    ax.set_xlabel("Drop in AUC when the input is shuffled")
    ax.grid(axis="y", visible=False)
    _save(fig, out / "fig4_feature_importance.png")

    # Fig 5: walk-forward uplift by test year with CI
    if wf is not None:
        fig, ax = plt.subplots(figsize=(4.6, 3.4))
        x = wf.test_year.astype(str)
        ax.bar(x, wf["Hybrid - Sub-grade"] * 100, color="#257de0", width=0.5)
        ax.errorbar(x, wf["Hybrid - Sub-grade"] * 100,
                    yerr=[(wf["Hybrid - Sub-grade"] - wf["CI low"]) * 100, (wf["CI high"] - wf["Hybrid - Sub-grade"]) * 100],
                    fmt="none", ecolor=INK, capsize=4, lw=1)
        ax.axhline(0, color=INK2, lw=1)
        ax.set_ylabel("Hybrid minus sub-grade return (pp)")
        ax.set_xlabel("Test year (model trained on earlier years only)")
        _save(fig, out / "fig5_walk_forward.png")

    # Fig 6: month-by-month returns in 2015
    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.plot(vw.issue_month, vw.A * 100, color=color_of("Hybrid"), marker="o", ms=4, lw=2, label="Hybrid")
    ax.plot(vw.issue_month, vw.B * 100, color=color_of("LendingClub sub-grade"), marker="o", ms=4, lw=2, label="LendingClub sub-grade")
    ax.set_ylabel("Return of vintage, 50% funded (%)")
    ax.legend(fontsize=7.5)
    _save(fig, out / "fig6_vintage_returns.png")


def write_summary(results, metrics, profile, stability, curve, risk, within, drift, importance, wf, out):
    e = results["economics"]
    b = e["bootstrap"]
    pivot = curve.pivot(index="strategy", columns="approval_rate", values="portfolio_return")
    fmt = lambda d: f"{d['mean_diff']:.2%} (95% CI {d['ci_low']:.2%} to {d['ci_high']:.2%}, one-sided p = {d['p_value_one_sided']:.3f})"
    r = results["robustness"]
    lines = [
        "# Results summary (all numbers reproduced by run_pipeline.py)\n",
        f"Sample: {results['sample']}\n",
        f"Tuned hyperparameters (chosen on 2014 validation log-loss): {results['hyperparameters']}\n",
        "## Table 1. Accuracy of default predictions (2015 test loans)\n", metrics.round(4).to_markdown(), "",
        "## Table 2. Portfolio return (net of 1% fee) by approval rate, %\n", (pivot * 100).round(2).to_markdown(), "",
        f"## Table 3. Risk-adjusted performance at {e['headline_approval_rate']:.0%} approval\n", risk.round(4).to_markdown(), "",
        "## Headline\n",
        f"- Ranking rule per source (chosen on 2014 validation loans): {e['rule_chosen_on_validation']}",
        f"- Hybrid vs LendingClub sub-grades: **{fmt(b['hybrid_vs_subgrade'])}** = ${e['value_per_capital']:,.0f} per ${config.CAPITAL / 1e6:.0f}m",
        f"- Hybrid vs logistic scorecard: {fmt(b['hybrid_vs_logit'])}",
        f"- Hybrid vs plain ensemble (value of the time-series recalibration): {fmt(b['hybrid_vs_ensemble'])}",
        f"- Plain ensemble vs sub-grades: {fmt(b['ensemble_vs_subgrade'])}",
        f"- SARIMAX level forecast: {results['hybrid_level_forecast']}", "",
        "## Table 4. Robustness: every source on the same ranking rule\n",
        pd.read_csv(out / "robustness_same_rule.csv", index_col=0).round(4).to_markdown(), "",
        f"- Grades A-C rule vs hybrid at the same share: {r['grades_A_to_C']}",
        f"- Hybrid beat sub-grades in {r['vintages_won']} of {r['vintages']} monthly vintages", "",
    ]
    if wf is not None:
        lines += ["## Table 5. Walk-forward validation (train on earlier years only)\n", wf.round(4).to_markdown(index=False), ""]
    lines += [
        "## Table 6. AUC within each LendingClub grade\n", within.round(4).to_markdown(index=False), "",
        "## Table 7. Feature importance (permutation, ensemble)\n", importance.head(12).round(4).to_markdown(index=False), "",
        "## Table 8. Feature drift, train vs test (PSI)\n", drift.head(8).round(4).to_markdown(index=False), "",
        "## Model stability by quarter (hybrid)\n", stability.round(4).to_markdown(index=False), "",
        f"## Borrower segments (k = {results['segments']['k']})\n", profile.round(4).to_markdown(), "",
        "## Reinforcement learning\n", pd.DataFrame(results["rl"]).round(4).to_markdown(index=False), "",
        "## Time-series forecasts of vintage default rates (MAE)\n", str(results["timeseries_mae"]), "",
    ]
    if "genai_text_study" in results:
        lines += ["## Generative AI: text features\n", str(results["genai_text_study"]), ""]
    (out / "summary.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
