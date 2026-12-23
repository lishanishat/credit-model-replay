"""The only doorway between loan data and a model.

Two checks guard it. A feature must be on the approved list, and it must not match a
pattern for something learned after the loan was made. The second check still protects
us if someone adds a bad column to the approved list by mistake.
"""

from collections.abc import Iterable
from fnmatch import fnmatchcase

import pandas as pd

from creditreplay.config import load_features

BANNED_PATTERNS = (
    # outcomes, and columns this project derives from them
    "loan_status",
    "default",
    "label*",
    # payments and recoveries
    "total_pymnt*",
    "total_rec_*",
    "recoveries",
    "collection_recovery_fee",
    "out_prncp*",
    "last_*",
    "next_pymnt_d",
    "pymnt_plan",
    # hardship plans and settlements
    "hardship_*",
    "deferral_term",
    "payment_plan_start_date",
    "orig_projected_additional_accrued_interest",
    "settlement_*",
    "debt_settlement_*",
    # used to filter or evaluate, never to predict
    "issue_d",
    "funded_amnt*",
    "term",
)


class LeakageError(ValueError):
    """A column that must not reach the model was requested as a feature."""


def banned_columns(columns: Iterable[str]) -> list[str]:
    return [c for c in columns if any(fnmatchcase(c.lower(), p) for p in BANNED_PATTERNS)]


def feature_matrix(loans: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """Return the requested features, or raise LeakageError."""
    if banned := banned_columns(features):
        raise LeakageError(f"Known only after the loan was made, or evaluation-only: {banned}")
    approved = set(load_features())
    if unapproved := [c for c in features if c not in approved]:
        raise LeakageError(f"Not listed in configs/features.yaml: {unapproved}")
    return loans.loc[:, features].copy()
