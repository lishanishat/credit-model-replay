"""Out-of-time split. (written by Lisha, M2)"""

import pandas as pd


def time_split(issue_d: pd.Series, windows: dict[str, tuple[str, str]]) -> dict[str, pd.Series]:
    """One boolean mask per window, aligned to issue_d's index.

    windows maps a name to (first month, last month), written YYYY-MM, both included.
    Raise ValueError if any two windows overlap. Loans outside every window are in no mask.

    Hint: Series.dt.to_period("M") makes months easy to compare.
    """
    raise NotImplementedError("Lisha writes this in M2")
