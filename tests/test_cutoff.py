"""Lisha's M4 tests. Delete the pytestmark line when you start on cutoff.py."""

import numpy as np
import pytest

from creditreplay.cutoff import choose_cutoff

pytestmark = pytest.mark.xfail(raises=NotImplementedError, reason="Lisha writes this in M4")


def pick(probs, gain, funded, candidates, min_rate):
    arrays = (np.array(x, dtype=float) for x in (probs, gain, funded))
    return choose_cutoff(*arrays, np.array(candidates), min_rate)


def test_ignores_cutoffs_below_the_minimum_approval_rate():
    probs, gain = [0.05, 0.10, 0.20, 0.40], [30, -10, -50, -100]
    assert pick(probs, gain, [100] * 4, [0.05, 0.10, 0.20, 0.40], 0.5) == 0.10


def test_tie_goes_to_the_higher_cutoff():
    probs, gain = [0.05, 0.10, 0.20, 0.40], [10, 10, 10, -10]
    assert pick(probs, gain, [100] * 4, [0.10, 0.20, 0.40], 0.25) == 0.20


def test_return_is_per_dollar_not_an_average_of_loan_returns():
    probs, gain, funded = [0.1, 0.2, 0.3], [10, 80, 5], [100, 1000, 10]
    assert pick(probs, gain, funded, [0.1, 0.2, 0.3], 0.3) == 0.1


def test_no_qualifying_cutoff_is_an_error():
    with pytest.raises(ValueError):
        pick([0.5, 0.6], [1, 1], [100, 100], [0.1], 0.5)
