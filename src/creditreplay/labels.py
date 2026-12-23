"""When did each loan's outcome become known?"""

import pandas as pd


def label_available_date(
    issue_d: pd.Series,
    last_pymnt_d: pd.Series,
    default: pd.Series,
    chargeoff_lag_months: int,
) -> pd.Series:
    """Month in which each loan's outcome became known.

    default is 1 (defaulted), 0 (fully paid) or missing (unresolved).
    Dates are first-of-month timestamps, and so is the result.

    - Fully paid: last_pymnt_d.
    - Defaulted: last_pymnt_d + lag, or issue_d + lag if the borrower never paid.
    - Unresolved: NaT.

    """
    paid = default.eq(0).fillna(False).astype(bool)
    defaulted = default.eq(1).fillna(False).astype(bool)
    # A borrower who never paid has no last payment, so count from the issue month instead.
    charged_off = last_pymnt_d.fillna(issue_d) + pd.DateOffset(months=chargeoff_lag_months)
    # Start with the charge-off date for defaults only, then fill in the paid-off loans.
    # Anything that is neither stays NaT.
    return charged_off.where(defaulted).mask(paid, last_pymnt_d)


def known_as_of(label_date: pd.Series, as_of: pd.Timestamp) -> pd.Series:
    """True where the outcome was known on or before as_of. NaT is never known."""
    return label_date <= as_of  # any comparison with NaT is False
