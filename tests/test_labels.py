"""Lisha's M1 tests. Delete the pytestmark line when you start on labels.py."""

import pandas as pd
import pytest

from creditreplay.labels import known_as_of, label_available_date

pytestmark = pytest.mark.xfail(raises=NotImplementedError, reason="Lisha writes this in M1")


def months(*values):
    return pd.Series(pd.to_datetime(list(values), format="%Y-%m"))


ISSUED = months("2013-01", "2013-01", "2013-01", "2013-01")
LAST_PAID = months("2014-03", "2014-03", None, "2019-03")
DEFAULT = pd.Series([0, 1, 1, pd.NA], dtype="Int8")


def test_label_dates_with_five_month_lag():
    got = label_available_date(ISSUED, LAST_PAID, DEFAULT, chargeoff_lag_months=5)
    pd.testing.assert_series_equal(
        got, months("2014-03", "2014-08", "2013-06", None), check_names=False, check_dtype=False
    )


def test_label_dates_with_no_lag():
    got = label_available_date(ISSUED, LAST_PAID, DEFAULT, chargeoff_lag_months=0)
    pd.testing.assert_series_equal(
        got, months("2014-03", "2014-03", "2013-01", None), check_names=False, check_dtype=False
    )


def test_known_as_of_includes_the_month_itself_and_never_unresolved():
    got = known_as_of(months("2014-03", "2014-08", None), pd.Timestamp("2014-03-01"))
    assert got.tolist() == [True, False, False]
