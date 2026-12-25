# Features

Every column a model may see, and why it was known when the loan was made.
`configs/features.yaml` is the list the code uses; a test checks that this file covers it.

"Credit report" means the report pulled when the borrower applied.

## LendingClub's own risk outputs

Known at origination, so they do not leak the outcome. They are conclusions from LendingClub's
risk model, though, so the challenger model is trained without them.

| Feature | Why it is safe |
|---|---|
| `grade` | Assigned by LendingClub before the loan was offered |
| `sub_grade` | Finer version of `grade`, assigned at the same time |
| `int_rate` | Set from the sub-grade before the loan was issued |
| `installment` | Computed at origination from amount, term and `int_rate` |

## Borrower and request

| Feature | Why it is safe |
|---|---|
| `loan_amnt` | Amount requested on the application |
| `annual_inc` | Income stated on the application |
| `dti` | Monthly debt payments / monthly income, computed at application |
| `emp_length` | Employment length stated on the application |
| `fico_range_low` | FICO range at origination (not the later `last_fico_range_low`) |
| `fico_range_high` | FICO range at origination (not the later `last_fico_range_high`) |
| `revol_util` | Credit report: share of revolving credit in use |
| `revol_bal` | Credit report: revolving balance |
| `open_acc` | Credit report: open accounts |
| `total_acc` | Credit report: accounts ever opened |
| `pub_rec` | Credit report: derogatory public records |
| `pub_rec_bankruptcies` | Credit report: bankruptcies |
| `delinq_2yrs` | Credit report: 30+ day delinquencies in the 2 years before applying |
| `inq_last_6mths` | Credit report: inquiries in the 6 months before applying |
| `mort_acc` | Credit report: mortgage accounts |
| `total_rev_hi_lim` | Credit report: total revolving credit limit |
| `avg_cur_bal` | Credit report: average balance across accounts |
| `bc_util` | Credit report: bankcard balance / limit |
| `pct_tl_nvr_dlq` | Credit report: percent of accounts never delinquent |
| `num_actv_bc_tl` | Credit report: active bankcard accounts |
| `num_actv_rev_tl` | Credit report: active revolving accounts |

The credit-report fields rely on LendingClub's data dictionary for their timing. The file has no
report date, so the timing cannot be verified row by row.
