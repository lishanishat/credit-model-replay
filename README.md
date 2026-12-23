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

## Run it

```bash
make setup && make data && make test
```

## Credit

Extends flit.ai, a 3-person AI4ALL Ignite project (Joseph Salvador, Fenet Diriba, Lisha Nishat;
https://github.com/a-jaa/flit). This repo was designed and built by Lisha Nishat with AI coding
assistance.
