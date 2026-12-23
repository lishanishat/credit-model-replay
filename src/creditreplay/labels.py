"""When did each loan's outcome become known? (written by Lisha, M1)"""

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

    Hints: Series.fillna, Series.where, and pd.DateOffset(months=...).
    """
    raise NotImplementedError("Lisha writes this in M1")


def known_as_of(label_date: pd.Series, as_of: pd.Timestamp) -> pd.Series:
    """True where the outcome was known on or before as_of. NaT is never known."""
    raise NotImplementedError("Lisha writes this in M1")
