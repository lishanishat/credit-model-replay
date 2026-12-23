# Project log

What was done, what was decided and what is still open. All numbers come from
`reports/results.json`.

## Starting point

flit.ai was a 3-person AI4ALL Ignite project: a LightGBM loan-default model on LendingClub data.
This repo asks what happens after such a model is put to use. No team code is copied here.

## What was built

| Stage | Content |
|---|---|
| Setup | Pinned environment, data checksum, tests, CI, `make all` |
| Earlier repos | Checked the claims of the team repo and the fork against code and data |
| M1 | Cleaning and audit: which loans have outcomes that can be trusted |
| M2 | Random split against out-of-time split |
| M3 | Model against LendingClub's `sub_grade`, with and without LendingClub's own fields |
| M4 | Calibration and cutoff selection |
| Label delay | Training on only the outcomes known at the time |

## Main decisions

| Decision | Reason |
|---|---|
| 36-month loans only | Longer loans have fewer finished outcomes |
| Train Oct 2012 to Dec 2014 | Several features are mostly missing before then |
| Choices committed before testing | So test results could not steer them |
| Equal training sizes in M2 | So only the kind of split differs |
| 80% approval rate | A convention fixed in advance; 60%, 70% and 90% are also reported |
| Charge-off known 5 months after last payment | No charge-off date exists; 0 and 8 months are also reported |

## Findings

- AUC on test loans: `sub_grade` 0.6814, model 0.6993, model without LendingClub's fields 0.6737.
- A random split flattered the model by 0.0046 AUC on the same loans.
- Calibration error (ECE) was 0.295 with class weighting and 0.0052 after Platt scaling.
- The return-based cutoff earned 7.19% per dollar, approving everyone 6.16%, and the best-F1 cutoff
  7.25%. The chosen cutoff did not win, and it was not changed afterwards.
- Trained only on outcomes known by June 2015, AUC was 0.6537 against 0.7029 with hindsight
  labels. That model also had far fewer training loans.

## Checks

- An independent review before testing found problems that were fixed before any test loan was
  scored.
- A second review compared the written claims with the results file and code.
- A fresh clone ran `make all` and reproduced `results.json` with no differences. It used a local
  copy of the raw file.

## Still open

- Drift monitoring (PSI) and a retraining backtest. `make backtest` and `psi.py` are placeholders.
- The Kaggle download path has not been run.
- No intervals yet for the return differences between policies or for the label-delay results.
- A table separating the team project's parts from this repo.

## Related

- [Data audit](AUDIT.md), [features](FEATURES.md)
- [Earlier fork's README](../earlier-fork/README.md)
- [Team repo](https://github.com/a-jaa/flit)
