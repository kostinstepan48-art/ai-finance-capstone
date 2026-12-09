# Results summary (all numbers reproduced by run_pipeline.py)

Sample: {'train': 172430, 'validation': 162570, 'test': 283026, 'default_rate': {'train': np.float64(0.12470567766629936), 'validation': np.float64(0.13726394783785445), 'test': np.float64(0.14886264866125373)}, 'missing_share': {'emp_length_yrs': 0.05851695559733733, 'mort_acc': 0.05592483164138726, 'revol_util': 0.000553374777112937, 'pub_rec_bankruptcies': 4.854164711516991e-06, 'payment_to_income': 3.2361098076779943e-06, 'loan_to_income': 3.2361098076779943e-06}}

Tuned hyperparameters (chosen on 2014 validation log-loss): {'logit': {'C': 0.05}, 'gbm': {'learning_rate': 0.03, 'leaves': 31, 'min_leaf': 200}, 'rf': {'min_leaf': 50}, 'mlp': {'hidden': 256, 'dropout': 0.5}}

## Table 1. Accuracy of default predictions (2015 test loans)

|                                       |    AUC |   Gini |   Brier |   LogLoss |   Mean PD |   Actual default rate |
|:--------------------------------------|-------:|-------:|--------:|----------:|----------:|----------------------:|
| Logistic scorecard                    | 0.6812 | 0.3625 |  0.1238 |    0.4101 |    0.0949 |                0.1489 |
| Gradient boosting                     | 0.6854 | 0.3708 |  0.1218 |    0.4017 |    0.1074 |                0.1489 |
| Random forest                         | 0.6811 | 0.3623 |  0.1219 |    0.4002 |    0.1158 |                0.1489 |
| Neural network (MLP)                  | 0.6903 | 0.3805 |  0.1209 |    0.3977 |    0.1134 |                0.1489 |
| Ensemble (GBM + RF + MLP)             | 0.6905 | 0.381  |  0.1212 |    0.3982 |    0.1122 |                0.1489 |
| LendingClub sub-grade                 | 0.6784 | 0.3568 |  0.1216 |    0.3989 |    0.1242 |                0.1489 |
| Hybrid (ensemble + time-series level) | 0.6906 | 0.3812 |  0.1195 |    0.392  |    0.1406 |                0.1489 |

## Table 2. Portfolio return (net of 1% fee) by approval rate, %

| strategy                                                |   0.1 |   0.2 |   0.3 |   0.4 |   0.5 |   0.6 |   0.7 |   0.8 |   0.9 |   1.0 |
|:--------------------------------------------------------|------:|------:|------:|------:|------:|------:|------:|------:|------:|------:|
| Ensemble (GBM + RF + MLP) (expected return)             |  7.29 |  6.82 |  6.46 |  6.26 |  6.05 |  6    |  5.85 |  5.7  |  5.59 |  5.29 |
| Gradient boosting (expected return)                     |  6.88 |  6.44 |  6.14 |  5.99 |  5.89 |  5.84 |  5.76 |  5.66 |  5.55 |  5.29 |
| Hybrid (ensemble + time-series level) (expected return) |  7.86 |  7.34 |  6.93 |  6.72 |  6.49 |  6.31 |  6.11 |  5.91 |  5.71 |  5.29 |
| LendingClub sub-grade (benchmark, lowest PD)            |  5.4  |  5.66 |  5.74 |  5.86 |  5.99 |  6.01 |  5.91 |  5.82 |  5.67 |  5.29 |
| Logistic scorecard (benchmark, expected return)         |  5.47 |  5.65 |  5.66 |  5.58 |  5.55 |  5.53 |  5.51 |  5.49 |  5.44 |  5.29 |
| Neural network (MLP) (expected return)                  |  7.12 |  6.79 |  6.5  |  6.32 |  6.16 |  6.05 |  5.94 |  5.81 |  5.63 |  5.29 |
| Random forest (expected return)                         |  6.68 |  6.46 |  6.17 |  5.92 |  5.83 |  5.75 |  5.68 |  5.57 |  5.48 |  5.29 |

## Table 3. Risk-adjusted performance at 50% approval

|                       |   net_return |   gross_return |   riskfree_return |   excess_return |   vintage_sd |   vintage_sharpe |   worst_vintage_excess |   default_rate |   loss_rate |   loans |
|:----------------------|-------------:|---------------:|------------------:|----------------:|-------------:|-----------------:|-----------------------:|---------------:|------------:|--------:|
| Hybrid                |       0.0649 |         0.0757 |            0.0158 |          0.0495 |       0.0059 |           8.4416 |                 0.0337 |         0.131  |      0.0487 |  141513 |
| Ensemble              |       0.0605 |         0.0713 |            0.0158 |          0.0457 |       0.0076 |           6.0461 |                 0.0273 |         0.1558 |      0.0601 |  141513 |
| LendingClub sub-grade |       0.0599 |         0.0706 |            0.0158 |          0.0446 |       0.0043 |          10.3119 |                 0.0333 |         0.0826 |      0.0285 |  141513 |
| Logistic scorecard    |       0.0555 |         0.0662 |            0.0158 |          0.0406 |       0.0081 |           5.0162 |                 0.0219 |         0.1711 |      0.0668 |  141513 |
| Fund everything       |       0.0529 |         0.0635 |            0.0158 |          0.0377 |       0.0061 |           6.1637 |                 0.0225 |         0.1489 |      0.0556 |  283026 |
| Grades A-C only       |       0.0576 |         0.0683 |            0.0158 |          0.0425 |       0.0053 |           8.0641 |                 0.0298 |         0.1244 |      0.0445 |  239266 |

## Headline

- Ranking rule per source (chosen on 2014 validation loans): {'LendingClub sub-grade': 'lowest PD', 'Logistic scorecard': 'expected return', 'Gradient boosting': 'expected return', 'Random forest': 'expected return', 'Neural network (MLP)': 'expected return', 'Ensemble (GBM + RF + MLP)': 'expected return', 'Hybrid (ensemble + time-series level)': 'expected return'}
- Hybrid vs LendingClub sub-grades: **0.51% (95% CI 0.37% to 0.64%, one-sided p = 0.000)** = $504,900 per $100m
- Hybrid vs logistic scorecard: 0.94% (95% CI 0.84% to 1.03%, one-sided p = 0.000)
- Hybrid vs plain ensemble (value of the time-series recalibration): 0.44% (95% CI 0.37% to 0.51%, one-sided p = 0.000)
- Plain ensemble vs sub-grades: 0.08% (95% CI -0.09% to 0.24%, one-sided p = 0.180)
- SARIMAX level forecast: {'validation_mean': 0.12372105745941979, 'test_mean': 0.14062318922848635}

## Table 4. Robustness: every source on the same ranking rule

|                       |   expected return |   lowest PD |
|:----------------------|------------------:|------------:|
| Hybrid                |            0.0649 |      0.0641 |
| Ensemble              |            0.0605 |      0.0639 |
| LendingClub sub-grade |            0.0481 |      0.0599 |
| Logistic scorecard    |            0.0555 |      0.0619 |
| Hybrid - sub-grade    |            0.0168 |      0.0042 |
| Hybrid - logistic     |            0.0094 |      0.0021 |

- Grades A-C rule vs hybrid at the same share: {'share': 0.8453852296255467, 'grades_A_to_C': 0.0576171021404463, 'hybrid_same_share': 0.058281252787057654}
- Hybrid beat sub-grades in 12 of 12 monthly vintages

## Table 5. Walk-forward validation (train on earlier years only)

|   test_year |   train_loans |   test_loans |   test_default_rate |   Hybrid AUC |   Hybrid return | Hybrid rule     |   Ensemble AUC |   Ensemble return | Ensemble rule   |   Logistic AUC |   Logistic return | Logistic rule   |   Sub-grade AUC |   Sub-grade return | Sub-grade rule   |   Fund everything return |   Hybrid - Sub-grade |   CI low |   CI high |
|------------:|--------------:|-------------:|--------------------:|-------------:|----------------:|:----------------|---------------:|------------------:|:----------------|---------------:|------------------:|:----------------|----------------:|-------------------:|:-----------------|-------------------------:|---------------------:|---------:|----------:|
|        2013 |         28538 |       100422 |              0.1233 |       0.6543 |          0.1138 | expected return |         0.6546 |            0.1138 | expected return |         0.6567 |            0.114  | expected return |          0.6474 |             0.11   | expected return  |                   0.0984 |               0.0038 |   0.0022 |    0.0053 |
|        2014 |         72008 |       162570 |              0.1373 |       0.6723 |          0.091  | expected return |         0.671  |            0.0903 | expected return |         0.6616 |            0.0882 | expected return |          0.6572 |             0.0834 | expected return  |                   0.0773 |               0.0076 |   0.0066 |    0.0089 |
|        2015 |        172430 |       283026 |              0.1489 |       0.6906 |          0.0649 | expected return |         0.6905 |            0.0605 | expected return |         0.6812 |            0.0555 | expected return |          0.6784 |             0.0599 | lowest PD        |                   0.0529 |               0.005  |   0.0037 |    0.0064 |

## Table 6. AUC within each LendingClub grade

| grade   |   loans |   default_rate |   Hybrid |   LendingClub sub-grade |   Logistic scorecard |
|:--------|--------:|---------------:|---------:|------------------------:|---------------------:|
| A       |   70118 |         0.0542 |   0.6409 |                  0.5979 |               0.6291 |
| B       |   91725 |         0.119  |   0.5918 |                  0.5551 |               0.5797 |
| C       |   77423 |         0.1944 |   0.586  |                  0.5337 |               0.5703 |
| D       |   32711 |         0.2622 |   0.5758 |                  0.5291 |               0.5596 |
| E       |    9443 |         0.3284 |   0.5624 |                  0.5096 |               0.5474 |

## Table 7. Feature importance (permutation, ensemble)

| feature            |   auc_drop |
|:-------------------|-----------:|
| int_rate           |     0.0529 |
| fico               |     0.0099 |
| dti                |     0.0062 |
| inq_last_6mths     |     0.0053 |
| open_acc           |     0.005  |
| annual_inc_log     |     0.0043 |
| payment_to_income  |     0.0042 |
| revol_bal_log      |     0.0039 |
| addr_state         |     0.0026 |
| emp_length_yrs     |     0.0025 |
| home_ownership     |     0.0022 |
| credit_hist_months |     0.0022 |

## Table 8. Feature drift, train vs test (PSI)

| feature            |   PSI_train_vs_test |
|:-------------------|--------------------:|
| int_rate           |              0.2487 |
| dti                |              0.0829 |
| inq_last_6mths     |              0.057  |
| fico               |              0.0556 |
| credit_hist_months |              0.054  |
| open_acc           |              0.0375 |
| revol_util         |              0.0368 |
| delinq_2yrs        |              0.026  |

## Model stability by quarter (hybrid)

| quarter   |   loans |   default_rate |    AUC |
|:----------|--------:|---------------:|-------:|
| 2015Q1    |   56568 |         0.1483 | 0.685  |
| 2015Q2    |   64222 |         0.1538 | 0.6884 |
| 2015Q3    |   73567 |         0.1458 | 0.6945 |
| 2015Q4    |   88669 |         0.1482 | 0.6928 |

## Borrower segments (k = 3)

|   segment |   loans |   default_rate |   avg_int_rate |   avg_fico |   avg_dti |   avg_return |
|----------:|--------:|---------------:|---------------:|-----------:|----------:|-------------:|
|         2 |   37176 |         0.074  |         9.4243 |    742.88  |   11.0621 |       0.0686 |
|         1 |   64138 |         0.1155 |        13.4923 |    691.68  |   16.7913 |       0.1072 |
|         0 |   71116 |         0.1595 |        13.9702 |    689.471 |   18.139  |       0.0887 |

## Reinforcement learning

| policy                |   funded_share |   portfolio_return |   static_hybrid_same_share |
|:----------------------|---------------:|-------------------:|---------------------------:|
| Bandit, learns online |         0.4986 |             0.0646 |                     0.0649 |
| Bandit, frozen        |         0.4979 |             0.0641 |                     0.065  |

## Time-series forecasts of vintage default rates (MAE)

{'naive': 0.012931707564681245, 'sarimax': 0.008446590058761824, 'ml_bottom_up': 0.03631542241020138}

## Generative AI: text features

{'loans': 300, 'defaults': 30, 'baseline_inputs': ['int_rate', 'fico', 'dti', 'annual_inc_log'], 'auc_structured': 0.5695061728395061, 'auc_structured_plus_text': 0.5774074074074075, 'auc_gain': 0.007901234567901221, 'auc_gain_sd_across_folds': 0.10571111560957158, 'folds_with_gain': 12, 'folds': 25, 'llm_parsed_share': 1.0, 'default_rate_by_text_flag': {'mentions_stable_job': {'share_flagged': 0.17333333333333334, 'default_if_flagged': 0.09615384615384616, 'default_if_not': 0.10080645161290322}, 'mentions_financial_hardship': {'share_flagged': 0.1, 'default_if_flagged': 0.1, 'default_if_not': 0.1}, 'mentions_repayment_plan': {'share_flagged': 0.23, 'default_if_flagged': 0.043478260869565216, 'default_if_not': 0.11688311688311688}, 'mentions_other_debts': {'share_flagged': 0.8166666666666667, 'default_if_flagged': 0.08571428571428572, 'default_if_not': 0.16363636363636364}, 'tone_anxious': {'share_flagged': 0.04, 'default_if_flagged': 0.25, 'default_if_not': 0.09375}, 'tone_confident': {'share_flagged': 0.34, 'default_if_flagged': 0.058823529411764705, 'default_if_not': 0.12121212121212122}}}
