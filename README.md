# AI for consumer-loan investing (AI for Finance capstone, Type A)

**Problem.** An investor on a peer-to-peer lending platform must decide which loan applications
to fund. LendingClub already prices risk with grades A1-G5. Can AI pick a better portfolio, and
how much is that worth in money?

**Data.** LendingClub accepted loans 2007-2018 (Kaggle: "Lending Club Loan Data",
file `accepted_2007_to_2018Q4.csv.gz`, ~2.2M loans) and US macro series from FRED
(unemployment, Fed funds rate), downloaded automatically.

## Run it

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# put the Kaggle file in data/ (pandas reads the .gz directly)
python run_pipeline.py --data data/accepted_2007_to_2018Q4.csv.gz --no-llm   # ~5 min on a laptop CPU
```

The Kaggle file is not included (licence and size). Download `accepted_2007_to_2018Q4.csv.gz` from
<https://www.kaggle.com/datasets/wordsforthewise/lending-club> into `data/`. The FRED series used
(UNRATE, FEDFUNDS, GS3) are included in `data/` as downloaded, so results do not change when FRED
revises its history; delete them to download fresh copies.

Options: `--no-llm` skips the Claude steps, `--llm-sample 300` sets how many descriptions are sent (the reported results use 300),
`--no-walkforward` skips the 2013/2014 folds, `--fast` trains smaller models, `--nrows 200000` reads
part of the file while debugging. Everything is seeded (`src/config.py`, SEED = 42).

Results go to `outputs/`: `summary.md` (every manuscript table, numbered as in the manuscript),
`fig1`–`fig6` PNG figures, one CSV per table, `results.json`, and `run_log.txt`.

To test the code without the real data: `python tests/make_synthetic.py` then
`python run_pipeline.py --data data/synthetic_loans.csv --fast --no-llm` (fake numbers).

For the generative-AI steps, sign in once with `ant auth login` (or set `ANTHROPIC_API_KEY`).
Responses are saved in `outputs/llm_cache.json`, which is part of the repository, so the
generative-AI steps rerun identically and for free, with no API key. Only new descriptions need one.

## Design

| Course method | Where | What it does |
|---|---|---|
| Supervised learning | `src/models.py` | Logistic regression scorecard, the banking-industry standard (benchmark) |
| Tree-based ensembles | `src/models.py` | Gradient boosting (LightGBM or scikit-learn) and random forest for probability of default (PD) |
| Deep learning | `src/models.py` | PyTorch neural network (MLP) with dropout and early stopping |
| Unsupervised learning | `src/unsupervised.py` | k-means borrower segments (k chosen by silhouette) and isolation-forest anomaly score, both used as features and profiled |
| Time series | `src/timeseries.py`, `src/data.py` | Out-of-time split; lagged macro features; SARIMAX forecast of monthly vintage default rates vs naive and ML bottom-up; AUC stability by quarter |
| Hybrid (time series + ML) | `src/timeseries.py`, `run_pipeline.py` | SARIMAX forecasts each month's default *level*; the ensemble's PDs are shifted on the log-odds scale to match it, keeping the ensemble's ranking of loans within the month |
| Reinforcement learning | `src/rl.py` | Thompson-sampling contextual bandit that funds loans one at a time under a budget and learns from funded loans only |
| Generative AI | `src/genai.py` | Claude reads the borrower's free-text description into structured signals (incremental AUC test); Claude writes adverse-action explanations from the model's top reasons |
| Economic value | `src/economics.py` | Portfolio return at equal approval rates (net of the 1% servicing fee), bootstrap confidence intervals, $ value per $100m |
| Risk and error analysis | `src/evaluation.py` | Excess return over an amortising Treasury loan, vintage Sharpe ratio, worst vintage, loss rate; calibration, within-grade AUC, permutation importance, feature drift (PSI) |
| Tuning and walk-forward | `src/models.py`, `src/walkforward.py` | Grid search on the 2014 validation year; expanding-window refits for test years 2013, 2014, 2015 |

### Choices that matter for rigour (say these in the report)

* **No look-ahead in features.** Only fields known when the loan was listed are used; payment
  history, recoveries and status are used only to build the target and the realised return.
  Macro data is lagged one month because each month's figure is published the month after.
* **No censoring bias.** Only 36-month loans issued 2009-2015 are kept; all of them had matured
  by the end of the file. Later vintages would keep only loans that ended early, mostly defaults.
* **Out-of-time evaluation.** Train 2009-2013, validate 2014 (early stopping, bandit warm start),
  test 2015. The test year is never used for fitting.
* **Fair comparison.** Every strategy is compared at the same approval rate. Each PD source
  (LendingClub sub-grade history, logistic scorecard, AI models) can rank loans two ways: lowest PD
  first, or highest expected return (a mapping from PD and interest rate to realised return, fitted
  on 2014). Which rule a source uses is chosen on 2014 data only (fit on H1, judge on H2). A robustness
  table also puts every source on the same rule. "Fund everything" and "grades A-C only" are fixed-rule
  benchmarks.
* **Hybrid without look-ahead.** The validation-year PDs are recalibrated with a SARIMAX forecast
  fitted on 2009-2013 only, and the test-year PDs with one fitted on 2009-2014 only, so the
  expected-return mapping is fitted and applied on PDs built the same way.
* **Transaction costs.** Every return is net of LendingClub's 1% servicing fee on payments
  received; gross returns are reported alongside.
* **Statistical significance.** The return uplift is bootstrapped over test loans (95% CI, p-value).
* **Fair lending.** Location (`addr_state`) is never given as a reason for a decline.

### Limitations to discuss

* Training loans issued in 2013 had outcomes known only in 2016, so the 2015 test is not a pure
  real-time simulation. This is standard in LendingClub studies but worth stating.
* The online bandit assumes outcomes arrive immediately; the frozen variant does not.
* Return is total return over the loan's life, not an IRR; all loans have the same 36-month term.
  The vintage Sharpe ratio uses 12 monthly vintages and is not annualised.
* LendingClub stopped collecting descriptions in 2014, so text features are tested on 2009-2014
  loans only, not used in the 2015 test.
* Investors could not always get every loan they chose (fractional funding), which is ignored.
