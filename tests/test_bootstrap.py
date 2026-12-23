"""Lisha's M3 tests. Delete the pytestmark line when you start on bootstrap.py."""

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from creditreplay.bootstrap import paired_bootstrap_auc_diff

pytestmark = pytest.mark.xfail(raises=NotImplementedError, reason="Lisha writes this in M3")

RNG = np.random.default_rng(0)
Y = RNG.integers(0, 2, 500)
SCORE = Y + RNG.normal(0, 1.5, 500)
NOISE = RNG.normal(0, 1.5, 500)


def test_identical_scores_give_exactly_zero():
    assert paired_bootstrap_auc_diff(Y, SCORE, SCORE, 200) == (0.0, 0.0, 0.0)


def test_point_estimate_uses_the_full_data_and_interval_excludes_zero():
    diff, low, high = paired_bootstrap_auc_diff(Y, Y.astype(float), NOISE, 200)
    assert diff == pytest.approx(1.0 - roc_auc_score(Y, NOISE))
    assert 0 < low <= diff <= high


def test_resamples_are_paired():
    # Two nearly identical models: pairing gives a tiny interval, independent draws do not.
    almost = SCORE + RNG.normal(0, 0.01, 500)
    _, low, high = paired_bootstrap_auc_diff(Y, SCORE, almost, 200)
    assert high - low < 0.01


def test_same_seed_same_answer():
    first = paired_bootstrap_auc_diff(Y, SCORE, NOISE, 100, seed=7)
    assert first == paired_bootstrap_auc_diff(Y, SCORE, NOISE, 100, seed=7)
