"""Out-of-time split."""

import pandas as pd


def time_split(issue_d: pd.Series, windows: dict[str, tuple[str, str]]) -> dict[str, pd.Series]:
    """One boolean mask per window, aligned to issue_d's index.

    windows maps a name to (first month, last month), written YYYY-MM, both included.
    Raise ValueError if any two windows overlap. Loans outside every window are in no mask.

    """
    periods = {
        name: (pd.Period(first, "M"), pd.Period(last, "M"))
        for name, (first, last) in windows.items()
    }
    # Sorted by first month, any overlap shows up between neighbours.
    ordered = sorted(periods.values())
    for (_, earlier_last), (later_first, _) in zip(ordered, ordered[1:], strict=False):
        if later_first <= earlier_last:
            raise ValueError(f"windows overlap at {later_first}")
    month = issue_d.dt.to_period("M")
    return {name: month.between(first, last) for name, (first, last) in periods.items()}
