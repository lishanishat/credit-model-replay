"""Lisha's M5 tests. Delete the pytestmark line when you start on psi.py."""

import numpy as np
import pytest

from creditreplay.psi import psi

pytestmark = pytest.mark.xfail(raises=NotImplementedError, reason="Lisha writes this in M5")

REFERENCE = np.random.default_rng(0).normal(0, 1, 20_000)


def test_identical_distributions_give_about_zero():
    assert psi(REFERENCE, REFERENCE) == pytest.approx(0.0, abs=1e-9)


def test_shifted_distribution_is_large():
    assert psi(REFERENCE, REFERENCE + 1.0) > 0.25


def test_values_beyond_the_reference_range_are_still_counted():
    value = psi(REFERENCE, REFERENCE + 100.0)
    assert np.isfinite(value) and value > 1


def test_missing_values_have_their_own_bin():
    current = REFERENCE.copy()
    current[:6_000] = np.nan
    assert psi(REFERENCE, current) > 0.25


def test_discrete_matches_a_hand_calculation():
    reference = np.repeat([0.0, 1.0], [90, 10])
    current = np.repeat([0.0, 1.0], [50, 50])
    assert psi(reference, current, discrete=True) == pytest.approx(0.8789, abs=1e-4)
