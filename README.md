# Credit Risk Deployment Replay

**Would a loan default model still work after you launch it?**

I trained one on LendingClub loans from late 2012 to 2014 and tested it on 162K loans from late 2015.

- **It beat LendingClub's own risk grade, but only by a little:** 0.699 against 0.681 AUC.
- **It got worse when it could only learn from outcomes known at the time:** AUC fell from 0.70 to
  0.65. It also had far fewer loans to learn from.
- **Its risk scores became realistic after calibration:** it predicted 14.3% would default, and
  14.7% did.

AUC measures how well a model ranks risky loans above safe ones: 0.5 is guessing, 1.0 is perfect.
`sub_grade` is the risk grade LendingClub gave each loan.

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

A follow-up to flit.ai, a loan-default project built together by a 3-person AI4ALL Ignite team
(Joseph Salvador, Fenet Diriba, Lisha Nishat; https://github.com/a-jaa/flit).

## What this repo adds

| Question | Approach |
|---|---|
| Does the model hold up on later loans? | Split by issue month, with the test window kept for last |
| Does it beat LendingClub's own grade? | Compared with `sub_grade`, with and without LendingClub's fields |
| Can its output be read as a probability? | Unweighted model, calibrated on separate loans |
| Where should the cutoff go? | Chosen on validation loans and locked before testing |
| What could it have known at the time? | Retrained on only the outcomes known by mid-2015 |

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

## Which outcomes can be trusted?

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

## Random split against out-of-time split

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

## Against LendingClub's own grade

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

## Calibration and cutoff

Class weighting makes the scores far too high to be read as probabilities. An unweighted model with
Platt scaling was chosen on the calibration half.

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
- **Hindsight labels** in every section except label delay, as described under Method.
- **Money is simplified:** no time value and no LendingClub investor fee. Returns are not annual.
- **Small tuning grid,** and the best setting sat at its edge (most trees, fewest leaves).
- **No protected attributes** are in the data, so this project makes no claim about how outcomes
  differ between groups of people. It is not a compliance tool.

## Run it

```bash
make all
```

| Command | What it does |
|---|---|
| `make data` | Fetch the raw file and verify its checksum |
| `make audit` | Clean the data and run the label audit |
| `make evaluate` | Choose settings, then score the test window |
| `make report` | Rebuild the tables and figures from `reports/results.json` |
| `make test` | Lint and tests on synthetic data |

More: [project log](docs/PROJECT_LOG.md).
