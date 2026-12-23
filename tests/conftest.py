"""Synthetic loans shaped like the raw file. CI never sees real data."""

import numpy as np
import pandas as pd
import pytest

from creditreplay.config import load_features


@pytest.fixture
def raw_loans() -> pd.DataFrame:
    """200 invented loans: every feature plus the evaluation-only columns."""
    rng = np.random.default_rng(26)
    n = 200
    loans = pd.DataFrame({name: rng.random(n) for name in load_features()})
    loans["grade"] = rng.choice(list("ABCDEFG"), n)
    loans["sub_grade"] = loans["grade"] + rng.integers(1, 6, n).astype(str)
    loans["issue_d"] = rng.choice(["Jan-2013", "Jun-2014", "Dec-2015"], n)
    loans["loan_status"] = rng.choice(["Fully Paid", "Charged Off", "Current"], n)
    loans["last_pymnt_d"] = rng.choice(["Mar-2016", "Jan-2018", None], n)
    for column in ("total_pymnt", "recoveries", "collection_recovery_fee", "funded_amnt"):
        loans[column] = rng.random(n) * 1000
    return loans
