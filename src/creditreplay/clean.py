"""Raw CSV to one tidy table of 36-month loans.

Only fixed, row-by-row conversions happen here. Nothing is learned from the data (no medians,
no scaling), so cleaning cannot carry information from the test period into training.
"""

import pandas as pd

from creditreplay.config import load_features

EVALUATION = [
    "issue_d",
    "loan_status",
    "last_pymnt_d",
    "total_pymnt",
    "total_rec_prncp",
    "total_rec_int",
    "total_rec_late_fee",
    "recoveries",
    "collection_recovery_fee",
    "funded_amnt",
]
TEXT = ["term", "grade", "sub_grade", "emp_length", "int_rate", "revol_util"]
DATES = ["issue_d", "last_pymnt_d"]
EMP_LENGTH = {"< 1 year": 0, "1 year": 1, "10+ years": 10} | {f"{i} years": i for i in range(2, 10)}
POLICY_PREFIX = "Does not meet the credit policy"
DEFAULTS = {"Charged Off", "Default"}


def read_raw(path, chunksize: int = 200_000):
    """Yield the needed columns only, with explicit dtypes."""
    columns = [*load_features(), *EVALUATION, "term"]
    text = {*TEXT, *DATES, "loan_status"}
    dtypes = {c: "string" if c in text else "float64" for c in columns}
    yield from pd.read_csv(path, usecols=columns, dtype=dtypes, chunksize=chunksize)


def _percent(values: pd.Series) -> pd.Series:
    return pd.to_numeric(values.str.strip().str.rstrip("%"), errors="raise").astype("float64")


def _month(values: pd.Series) -> pd.Series:
    return pd.to_datetime(values, format="%b-%Y")


def convert(loans: pd.DataFrame) -> pd.DataFrame:
    """Turn text into numbers and dates, and add default (1, 0, or missing if unresolved)."""
    out = loans.drop(columns="term")
    letter = loans["grade"].map({g: i for i, g in enumerate("ABCDEFG", 1)})
    out["grade"] = letter.astype("float64")
    sub_grades = {f"{g}{n}": i * 5 + n for i, g in enumerate("ABCDEFG") for n in range(1, 6)}
    out["sub_grade"] = loans["sub_grade"].map(sub_grades).astype("float64")
    out["emp_length"] = loans["emp_length"].map(EMP_LENGTH).astype("float64")
    out["int_rate"] = _percent(loans["int_rate"])
    out["revol_util"] = _percent(loans["revol_util"])
    for column in DATES:
        out[column] = _month(loans[column])
    default = pd.Series(pd.NA, index=loans.index, dtype="Int8")
    default[loans["loan_status"].isin(DEFAULTS).fillna(False)] = 1
    default[(loans["loan_status"] == "Fully Paid").fillna(False)] = 0
    out["default"] = default
    return out


def clean(chunks, term_months: int = 36) -> tuple[pd.DataFrame, dict]:
    """Return the cleaned loans and the row counts at every step."""
    counts = dict.fromkeys(["raw_rows", "no_issue_date", "term_rows", "policy_exceptions"], 0)
    kept = []
    last_exception = pd.NaT
    for chunk in chunks:
        counts["raw_rows"] += len(chunk)
        dated = chunk[chunk["issue_d"].notna()]
        counts["no_issue_date"] += len(chunk) - len(dated)
        term = dated[dated["term"].str.strip() == f"{term_months} months"]
        counts["term_rows"] += len(term)
        exception = term["loan_status"].str.startswith(POLICY_PREFIX).fillna(False)
        counts["policy_exceptions"] += int(exception.sum())
        if exception.any():
            newest = _month(term.loc[exception, "issue_d"]).max()
            last_exception = newest if pd.isna(last_exception) else max(last_exception, newest)
        kept.append(convert(term[~exception]))
    loans = pd.concat(kept, ignore_index=True)
    counts["last_policy_exception_issue_month"] = (
        None if pd.isna(last_exception) else last_exception.strftime("%Y-%m")
    )
    counts["final_rows"] = len(loans)
    counts["resolved"] = int(loans["default"].notna().sum())
    counts["unresolved"] = int(loans["default"].isna().sum())
    counts["defaults"] = int((loans["default"] == 1).sum())
    no_payment = loans["last_pymnt_d"].isna()
    counts["defaults_without_last_pymnt_d"] = int((no_payment & (loans["default"] == 1)).sum())
    counts["paid_without_last_pymnt_d"] = int((no_payment & (loans["default"] == 0)).sum())
    return loans, counts


def payment_identity_gap(loans: pd.DataFrame) -> float:
    """Largest dollar gap between total_pymnt and the parts it should be made of."""
    parts = ["total_rec_prncp", "total_rec_int", "total_rec_late_fee", "recoveries"]
    return float((loans["total_pymnt"] - loans[parts].sum(axis=1)).abs().max())
