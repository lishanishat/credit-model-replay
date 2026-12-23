"""Lisha's M2 tests. Delete the pytestmark line when you start on split.py."""

import pandas as pd
import pytest

from creditreplay.split import time_split

pytestmark = pytest.mark.xfail(raises=NotImplementedError, reason="Lisha writes this in M2")

ISSUED = pd.Series(
    pd.to_datetime(["2012-09", "2012-10", "2014-12", "2015-01", "2015-07"], format="%Y-%m"),
    index=[10, 11, 12, 13, 14],
)
WINDOWS = {"train": ("2012-10", "2014-12"), "test": ("2015-01", "2015-06")}


def test_both_ends_are_included_and_outsiders_are_in_no_split():
    masks = time_split(ISSUED, WINDOWS)
    assert masks["train"].tolist() == [False, True, True, False, False]
    assert masks["test"].tolist() == [False, False, False, True, False]
    assert masks["train"].index.equals(ISSUED.index)


def test_overlapping_windows_are_refused():
    with pytest.raises(ValueError):
        time_split(ISSUED, {"a": ("2012-10", "2014-12"), "b": ("2014-12", "2015-06")})
