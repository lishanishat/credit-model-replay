# Credit Risk Deployment Replay

What happens to a loan-default model after you deploy it? This project replays deployment on
LendingClub loans, training only on outcomes that were actually known at each date.

**Status: in progress.** The setup is done. There are no model results yet.

## Data

Kaggle dataset `wordsforthewise/lending-club`, accepted loans. The data is not in this repo.

<!-- results:raw_file:start -->
| Raw file | Size (bytes) | SHA-256 |
|---|---:|---|
| `accepted_2007_to_2018Q4.csv.gz` | 392,582,231 | `55c16f75120f8976…` |
<!-- results:raw_file:end -->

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
| Results trained on a 10% sample of about 135K loans | The sample that reproduces the table has 89,857 loans | No |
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
model file are the team's, unchanged.

## Run it

```bash
make setup && make data && make test
```

## Credit

Extends flit.ai, a 3-person AI4ALL Ignite project (Joseph Salvador, Fenet Diriba, Lisha Nishat;
https://github.com/a-jaa/flit). This repo was designed and built by Lisha Nishat with AI coding
assistance.
