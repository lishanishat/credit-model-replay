# Label audit: which loan outcomes can we trust?

Run it with `make audit`. The queries are in `src/creditreplay/sql/`, and every number below
comes from the `audit_*` and `row_counts` sections of `reports/results.json` (rounded here).

## Words used here

- **Default:** the loan was charged off (or marked Default). **Resolved:** it has either
  defaulted or been fully paid. **Unresolved:** still running or late, so we do not know yet.
- **Snapshot:** the month the data was taken, 2019-03.
- **Censoring:** we stopped watching before the outcome happened.
- **Vintage (cohort):** all loans issued in the same period.

Of 1,607,316 loans, 586,548 were unresolved at the snapshot.

The label date depends on `last_pymnt_d`. It is missing for 1,692 of the 163,277 defaulted loans
(the borrower never paid) and for none of the fully paid ones.

## 1. Missing features

![Missingness](../reports/figures/audit_missingness.png)

A model can learn "this field is empty" as a clue. If a field is empty only because old loans
never collected it, the clue really means "this loan is old", which is useless for new loans.

Eight features were missing for more than half of the loans in at least one month before 2012-10:
`avg_cur_bal`, `bc_util`, `mort_acc`, `num_actv_bc_tl`, `num_actv_rev_tl`, `pct_tl_nvr_dlq`,
`pub_rec_bankruptcies` and `total_rev_hi_lim`. The last such month was 2012-08. From 2012-10 on,
no feature is missing for more than half of any month. **This supports starting training at
2012-10.**

It does not remove every trend:

- `emp_length` is missing more often in newer loans. By issue year the share rose from 3.0% (2010)
  to 9.1% (2018), and inside the training window it ranged from 3.5% to 6.9% by month. Missingness
  in this one field still tracks vintage.
- `bc_util` stays between 0.5% and 1.8% per month from 2012-10, and `pct_tl_nvr_dlq` reaches
  1.0% in its worst month. These are small.

## 2. Vintage curves

![Vintage curves](../reports/figures/audit_vintage.png)

Each line shows what share of a year's loans had defaulted by each month on book (months since
issue). The default month is the month of the last payment.

A loan is not charged off the moment payments stop. The data shows the delay: 4,268 defaults have
a last payment in 2018-10, but only 1,724 in 2018-11 and 323 in 2019-03. So the audit assumes a
5-month lag and stops each line where its youngest loan could still have been seen. Without this
rule, young cohorts would look safer than they are.

Comparing at the same age is fair. At 12 months on book, 5.3% of 2015 loans and 6.3% of 2016 loans
had defaulted.

## 3. How much is resolved

![Resolved share](../reports/figures/audit_resolved_share.png)

Old issue months are complete. Recent ones are not: only 54.9% of loans issued in 2016-12 were
resolved, and 3.4% of those issued in 2018-12.

## 4. Why "just drop the unfinished loans" is biased

![Default rate](../reports/figures/audit_default_rate.png)

A simple approach keeps only resolved loans and trains on them. The trouble is that the two
outcomes do not finish at the same speed. Among cohorts whose outcomes are known, by 12 months on
book 35% of eventual defaulters had already made their last payment, against 16% of the loans
that were eventually paid off. By 24 months it was 77% against 41%.

So if you look at a cohort part of the way through its life, the finished loans are not a fair
sample. Which loans are in it depends on the cohort's age, not only on how risky the borrowers are:

- 2016-12: the resolved-only default rate is 22.4%. The true eventual rate is not known; it can
  only be said to lie between 12.3% (no unfinished loan defaults) and 57.4% (all of them do).
- 2018-12: the resolved-only rate is 1.1%. Hardly any loan has had time to be charged off.

A model trained this way mixes "how old was the loan when we looked" into "how risky is the
borrower". Training only on outcomes known at the date the model would have been built stops the
model from seeing the future, but it does **not** remove this bias: young cohorts still contribute
only their early finishers. The label-delay results measure how large the effect is, by comparing
the training default rate with the eventual default rate of all
loans issued before the model date.

We cannot measure the exact size of the bias for unfinished months, because their true rate has
not happened yet. The chart shows the possible range instead of guessing.

## "Known" cohorts and the project's windows

A month counts as known when it, and every month before it, is at least 99% resolved. That holds
up to 2016-01. This is a rule of thumb: a few loans in the last known months are still open.

| Window | Issue months | Loans | Unresolved | Default rate |
|---|---|---:|---:|---|
| Train | 2012-10 to 2014-12 | 278,173 | 0 | 13.2% |
| Validation | 2015-01 to 2015-06 | 120,791 | 1 | 15.1% |
| Test | 2015-07 to 2015-12 | 162,382 | 146 | 14.7% to 14.8% |

The test window is almost, but not completely, resolved. Its 146 open loans can move the default
rate by only the small range shown.
