# Credit Risk Deployment Replay

A backtest of a LendingClub loan-default model: in one 2015 test window it added a small lift over
LendingClub's own `sub_grade` within accepted loans, a random split flattered it only slightly, and
it scored lower when it could learn only from outcomes known at the time.

![AUC of the model and of sub_grade](reports/figures/headline_auc.png)

<!-- results:headline:start -->
| Question (AUC on 2015 H2 loans) | Baseline | Result | Difference (95% interval) |
|---|---|---|---|
| Does the model add lift over `sub_grade` within accepted loans? | `sub_grade` 0.6814 | model 0.6993 | +0.0179 (+0.0158 to +0.0199) |
| How much does a random split flatter it? (same loans for both) | out-of-time 0.6993 | random split 0.7039 | +0.0046 (+0.0031 to +0.0062) |
| What if it could only learn from outcomes known by 2015-06? | hindsight labels 0.7029 | known labels 0.6537 | -0.0491 (no interval computed) |
<!-- results:headline:end -->

Reproduce the model results: `make all` (needs [uv](https://docs.astral.sh/uv/) and a Kaggle API token, or
the raw file in `data/raw/`).

Extends flit.ai, a 3-person AI4ALL Ignite project (Joseph Salvador, Fenet Diriba, Lisha Nishat;
https://github.com/a-jaa/flit).

## Problems in the team version that this repo addresses

| Team version | This repo |
|---|---|
| Cutoff 0.55 was picked on the test set, so its test metrics are optimistic | Cutoffs are chosen on validation loans and locked before testing |
| Trained with `scale_pos_weight`, yet its output is shown as a probability | Unweighted model, calibrated on separate loans |
| Random stratified split; `issue_d` was dropped, so no out-of-time test | Split by issue month |
| Medians were computed on the whole dataset before splitting | No imputation; LightGBM handles missing values |
| Features include `grade`, `sub_grade`, `int_rate` and `installment` | Tested with and without them, against `sub_grade` alone |

## Method

- **Loans:** 36-month LendingClub loans. Label 1 if charged off or default, 0 if fully paid.
  "Does not meet the credit policy" loans are excluded; all were issued before the training window.
- **Time split:** train on loans issued Oct 2012 to Dec 2014, choose settings on Jan to Jun 2015,
  test on Jul to Dec 2015. Hyperparameters were tuned on Jul to Dec 2014.
- **Locked before testing:** hyperparameters, calibration method and both cutoffs were chosen
  without test loans and committed before the test loans were scored.
- **Features:** 25 application-time fields ([docs/FEATURES.md](docs/FEATURES.md)). A test fails if
  a payment, recovery, hardship or settlement column reaches a model.
- **Matured labels:** the model, calibration and cutoff results below use outcomes as known in
  March 2019. They are an upper bound, not what could have been built in mid-2015. The label-delay
  section shows the difference.

<!-- results:raw_file:start -->
| Raw file | Size (bytes) | SHA-256 |
|---|---:|---|
| `accepted_2007_to_2018Q4.csv.gz` | 392,582,231 | `55c16f75120f8976…` |
<!-- results:raw_file:end -->

## M1. Which outcomes can be trusted?

<!-- results:rows:start -->
| Step | Loans |
|---|---|
| Rows in the raw file | 2,260,701 |
| 36-month loans | 1,609,754 |
| After removing credit-policy exceptions | 1,607,316 |
| With a known outcome | 1,020,768 |
<!-- results:rows:end -->

Recent loans are unfinished, and defaults and payoffs do not finish at the same speed, so dropping
unfinished loans distorts the default rate. Details, queries and charts: [docs/AUDIT.md](docs/AUDIT.md).

![Default rate by issue month](reports/figures/audit_default_rate.png)

## M2. Random split against out-of-time split

Both models train on the same number of loans. The two columns below are tested on **different**
loans with different default rates, so do not subtract them. The fair comparison, on loans neither
model trained on, is in the table at the top. It shows the random split flattering the model, by a
small amount.

<!-- results:splits:start -->
| Metric | Random split | Out-of-time, matured labels (upper bound) |
|---|---|---|
| Loans | 168,360 | 162,236 |
| Default rate | 14.04% | 14.71% |
| AUC | 0.6924 (0.6890 to 0.6956) | 0.6993 (0.6959 to 0.7025) |
| Gini | 0.3849 (0.3781 to 0.3913) | 0.3987 (0.3918 to 0.4051) |
| KS | 0.2834 (0.2782 to 0.2899) | 0.2894 (0.2842 to 0.2964) |
| PR-AUC | 0.2571 (0.2526 to 0.2615) | 0.2761 (0.2710 to 0.2810) |
| Log loss | 0.3770 (0.3742 to 0.3801) | 0.3877 (0.3843 to 0.3911) |
| Brier | 0.1138 (0.1127 to 0.1149) | 0.1181 (0.1167 to 0.1194) |
<!-- results:splits:end -->

## M3. Against LendingClub's own grade

<!-- results:models:start -->
| Score | AUC (95% interval) | Gini | KS |
|---|---|---|---|
| LendingClub `sub_grade` | 0.6814 (0.6778 to 0.6849) | 0.3629 | 0.2665 |
| Model with LendingClub features | 0.6993 (0.6959 to 0.7025) | 0.3987 | 0.2894 |
| Model without them | 0.6737 (0.6701 to 0.6771) | 0.3474 | 0.2521 |

| Paired AUC difference | Value (95% interval) |
|---|---|
| With LendingClub features minus `sub_grade` | +0.0179 (+0.0158 to +0.0199) |
| With minus without | +0.0257 (+0.0235 to +0.0278) |
| Without them minus `sub_grade` | -0.0077 (-0.0113 to -0.0043) |
<!-- results:models:end -->

**Net return per dollar** is (`total_pymnt` - `collection_recovery_fee` - `funded_amnt`) /
`funded_amnt`, summed over the approved loans. It ignores the time value of money and LendingClub's
investor fee. **Ties:** at a fixed approval rate, loans with the same score (such as one sub-grade)
are ordered at random with a fixed seed.

With `grade`, `sub_grade`, `int_rate` and `installment`, the model ranks loans better than
`sub_grade` alone. Without them it ranks **worse** than `sub_grade`: the borrower fields on their
own do not replace LendingClub's scorecard.

Money tells a slightly different story. At equal approval rates, both models' approved loans earned
more per dollar than `sub_grade`'s. No interval was computed for these return differences.

![Default rate and return by approval rate](reports/figures/approval_rates.png)

<!-- results:approval:start -->
| Policy | Approved | Default rate | Net return per dollar |
|---|---|---|---|
| Approve everyone | 100% | 14.71% | 6.16% |
| LendingClub `sub_grade` | 60% | 9.19% | 6.94% |
| LendingClub `sub_grade` | 70% | 10.45% | 6.84% |
| LendingClub `sub_grade` | 80% | 11.69% | 6.74% |
| LendingClub `sub_grade` | 90% | 12.95% | 6.58% |
| Model with LendingClub features | 60% | 8.69% | 7.30% |
| Model with LendingClub features | 70% | 9.86% | 7.24% |
| Model with LendingClub features | 80% | 11.20% | 7.05% |
| Model with LendingClub features | 90% | 12.71% | 6.73% |
| Model without them | 60% | 9.51% | 7.31% |
| Model without them | 70% | 10.59% | 7.17% |
| Model without them | 80% | 11.74% | 6.95% |
| Model without them | 90% | 13.01% | 6.65% |
<!-- results:approval:end -->

The 80% approval rate (decline the riskiest fifth) was fixed in advance as a convention; the other
rates show that the pattern does not depend on it.

**Swap set at 80%:** the loans on which the two policies disagree.

<!-- results:swaps:start -->
| Challenger | Group | Loans | Default rate | Net return | Funded |
|---|---|---|---|---|---|
| Model with LendingClub features | Approved by both | 118,562 | 10.47% | 7.01% | $1,560,011,675 |
| Model with LendingClub features | Only the model approves | 11,227 | 18.98% | 7.60% | $124,059,750 |
| Model with LendingClub features | Only `sub_grade` approves | 11,227 | 24.66% | 3.37% | $125,731,675 |
| Model with LendingClub features | Rejected by both | 21,220 | 30.89% | 1.93% | $270,029,825 |
| Model without them | Approved by both | 111,869 | 10.09% | 7.12% | $1,482,261,900 |
| Model without them | Only the model approves | 17,920 | 22.03% | 5.78% | $217,743,775 |
| Model without them | Only `sub_grade` approves | 17,920 | 21.70% | 3.97% | $203,481,450 |
| Model without them | Rejected by both | 14,527 | 32.62% | 1.16% | $176,345,800 |
<!-- results:swaps:end -->

## M4. Calibration and cutoff

Class weighting, as used in the team project, makes the scores far too high to be read as
probabilities. An unweighted model with Platt scaling was chosen on the calibration half.

![Reliability curve](reports/figures/reliability.png)

<!-- results:calibration:start -->
| Probabilities | Mean predicted | Brier | Log loss | ECE |
|---|---|---|---|---|
| Chosen: unweighted + platt | 14.32% | 0.1174 | 0.3855 | 0.0052 |
| Unweighted, uncalibrated | 12.51% | 0.1181 | 0.3877 | 0.0220 |
| Class-weighted, uncalibrated | 44.20% | 0.2115 | 0.6074 | 0.2949 |

Actual default rate on the test window: 14.71%.
<!-- results:calibration:end -->

<!-- results:cutoffs:start -->
| Rule | Cutoff | Approved | Default rate | Net return per dollar |
|---|---|---|---|---|
| Approve everyone | none | 100.00% | 14.71% | 6.16% |
| Best F1 | 0.175 | 68.65% | 9.71% | 7.25% |
| Best return per dollar | 0.190 | 73.34% | 10.29% | 7.19% |
<!-- results:cutoffs:end -->

A cutoff chosen for return per dollar beat approving everyone. It did **not** beat the best-F1
cutoff on the test loans, which earned slightly more (no interval on that gap). The case for
choosing by return is that F1 ignores interest earned and dollars lost, not that it won here.

## Label delay: what could the model actually have known?

A loan's outcome arrives late. LendingClub charges a loan off about five months after the last
payment, so a model built in June 2015 knew only some outcomes. Here the same settings are trained
on only those, under three assumed delays.

![AUC and predicted default rate by assumed delay](reports/figures/label_delay.png)

<!-- results:label_delay:start -->
| Charge-off lag | Training loans | Share of issued | Training default rate | Test AUC | Test Brier | Mean predicted |
|---|---|---|---|---|---|---|
| 0 months | 84,579 | 21.20% | 21.41% | 0.6826 | 0.1225 | 19.32% |
| 5 months | 77,980 | 19.55% | 14.76% | 0.6537 | 0.1250 | 8.06% |
| 8 months | 75,153 | 18.84% | 11.56% | 0.6328 | 0.1328 | 4.44% |
| Matured labels (hindsight) | 398,963 | 100.00% | 13.76% | 0.7029 | 0.1174 | 13.39% |

Model built as of 2015-06. Loans issued before then eventually defaulted at 13.76%; the test window at 14.71%.
<!-- results:label_delay:end -->

With as-of labels the model ranked loans worse than with hindsight, and worse the longer the
assumed delay. This does not isolate label timing: the as-of model also had only about a fifth as
many training loans. Its settings were tuned with hindsight labels. The average prediction swings
from well above the actual rate to far below it, so calibration depends heavily on an assumption
the data cannot confirm row by row. This is one test window with no intervals.

## Limitations

- **Accepted loans only.** Rejected applicants have no outcomes (survivorship bias), so nothing
  here says how a model would treat them.
- **No reject inference.** The rejected-loans file has only nine columns
  and no repayment outcomes.
- **Label dates are approximate.** There is no charge-off date; the 5-month lag is an assumption.
- **One test window** (six months of 2015). Drift and retraining policies are not yet studied.
- **Hindsight in M2 to M4**, as described under Method.
- **Money is simplified:** no time value and no LendingClub investor fee. Returns are not annual.
- **Small tuning grid,** and the best setting sat at its edge (most trees, fewest leaves).
- **No protected attributes** are in the data, so this project makes no claim about how outcomes
  differ between groups of people. It is not a compliance tool.

## Checking the earlier repos

Before building this, I tested what the team project and my older fork claim against their code
and the raw data. `make check-references` reruns the measurements (it needs both repos cloned
next to this one). Checked December 2026. Retrained figures use this repo's library versions,
since the original versions were not recorded.

<!-- results:references:start -->
**Team repo ([a-jaa/flit](https://github.com/a-jaa/flit))**

| Claim | What the code shows | Supported? |
|---|---|---|
| "Retrained on the full dataset" | Used a file cut off at 1,457,392 of 2,260,701 rows: 898,578 of 1,348,099 resolved loans, 0 of them issued before 2014 | No |
| Trained on "over 89,000" loans; "89,857 resolved loans" | The shipped model was trained on 629,004. 89,857 is the size of an earlier 10% sample | No |
| LightGBM: AUC 0.711, precision 0.34, recall 0.64, F1 0.45 | The shipped model gives AUC 0.730, precision 0.364, recall 0.582, F1 0.448. The table is out of date | No |
| Metadata file: AUC 0.7296, precision 0.3645, recall 0.5824, F1 0.4484 | Rescoring the shipped model reproduces them: AUC 0.7296 | Yes |
| Website: "validated" decision threshold of 0.55 | 0.55 is the best-F1 cutoff on the test set itself (sweep result: 0.55), so it was not validated on separate data | No |
| Logistic regression: AUC 0.715, precision 0.33, recall 0.67 | AUC 0.715, precision 0.327, recall 0.673 | Yes |
| Random forest: AUC 0.717, precision 0.35, recall 0.60 | AUC 0.715, precision 0.327, recall 0.656 | Not reproduced |
| Default rate from 5.4% (grade A) to 55.4% (grade G) | 10% sample: 6.22% to 55.43%. Their whole file: 5.92% to 52.35% | Grade G only |
| Correlations 0.96 (`int_rate`, `grade`), 0.95 (`loan_amnt`, `installment`), -0.13 (FICO, default) | 0.96, 0.95, -0.13 | Yes |
| Notebooks named `01_data_cleaning` and `02_model_training` | The files are `data_cleaning` and `model_evaluation` | No |
| Saved notebook outputs | The committed model outputs come from a run with a 479-row test set, so they show none of the table's numbers | No |

**My earlier fork ([lishanishat/credit-risk-assistant](https://github.com/lishanishat/credit-risk-assistant))**

| Claim | What the code shows | Supported? |
|---|---|---|
| 2,260,701 loans | 2,260,701 rows in the raw file | Yes |
| About 1.35M resolved loans, about 20% default | 1,348,099 and 19.98% from the raw file. The committed notebook output shows 898,578 | Yes, but not by the committed notebook |
| Results trained on a 10% sample of about 135K loans | The 10% sample that reproduces the logistic regression row has 89,857 loans; the other rows do not reproduce exactly | No |
| The app's LightGBM model: AUC 0.711 | The saved model file was trained on 1,115 loans and scores AUC 0.667 on the 10% sample's test split | No |
| LightGBM at threshold 0.45: precision 0.34, recall 0.64, F1 0.45 | Retrained: precision 0.326, recall 0.653, F1 0.435 | Not reproduced |
| Threshold 0.45 chosen as best F1 | The sweep on the retrained model picks 0.50 | Not reproduced |
| Explains each decision with SHAP | `app.py` in the fork on GitHub has no SHAP or other explanation | No |
| Adds full-dataset training, time-based validation and SHAP analysis | None is in the fork; its own roadmap lists all three as not done | No |
| About 37 leakage columns removed | The notebook output says 37 | Yes |
| The three models score within noise of each other | No interval was computed | Not shown |
<!-- results:references:end -->

**What the team project does.** 25 application-time features, including LendingClub's `grade`,
`sub_grade`, `int_rate` and `installment`. Label 1 for charged off or default, 0 for fully paid,
including "does not meet the credit policy" loans. Missing values filled with medians of the whole
dataset, before splitting. A random stratified 70/30 split (seed 26). Class-weighted LightGBM with
a 0.55 cutoff, served by FastAPI with SHAP factors.

**What my fork changed.** It rewrote the README and removed `issue_d` from the notebook's list of
dropped columns. The notebook was not rerun. From reading the code, that change would one-hot
encode `issue_d` as text; it does not create a time split. The app (Streamlit, 0.45 cutoff) and the
model file are unchanged from the team's
earlier version (commit `dcf89a8`).

## Run it

```bash
make all
```

| Command | What it does |
|---|---|
| `make data` | Fetch the raw file and verify its checksum |
| `make audit` | Clean the data and run the M1 audit |
| `make evaluate` | Choose settings, then score the test window |
| `make report` | Rebuild the tables and figures from `reports/results.json` |
| `make test` | Lint and tests on synthetic data |

More: [project log](docs/PROJECT_LOG.md), [earlier fork README](earlier-fork/README.md).
