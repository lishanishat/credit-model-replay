"""Fast weighted metrics must match slow, obvious versions. Synthetic data only."""

import numpy as np
import pytest
from scipy.stats import ks_2samp
from sklearn import metrics as sk

from creditreplay import metrics


def naive_ece(y, p):
    total = 0.0
    for b in range(10):
        inside = (p >= b / 10) & ((p < (b + 1) / 10) if b < 9 else (p <= 1))
        if inside.any():
            total += inside.mean() * abs(p[inside].mean() - y[inside].mean())
    return total


NAIVE = {
    "auc": sk.roc_auc_score,
    "gini": lambda y, p: 2 * sk.roc_auc_score(y, p) - 1,
    "ks": lambda y, p: ks_2samp(p[y == 1], p[y == 0]).statistic,
    "pr_auc": sk.average_precision_score,
    "log_loss": sk.log_loss,
    "brier": sk.brier_score_loss,
    "ece": naive_ece,
}


def data(n=400, decimals=2):
    """Rounding the probabilities creates many ties."""
    rng = np.random.default_rng(1)
    p = np.round(rng.beta(2, 8, n), decimals) + 0.0005
    return rng.binomial(1, p), p


@pytest.mark.parametrize("name", metrics.METRICS)
@pytest.mark.parametrize("decimals", [1, 2, 8])
def test_point_value_matches_the_naive_version(name, decimals):
    y, p = data(decimals=decimals)
    assert metrics.evaluate(name, y, p) == pytest.approx(NAIVE[name](y, p), abs=1e-12)


@pytest.mark.parametrize("name", metrics.METRICS)
def test_bootstrap_matches_resampling_the_rows(name):
    y, p = data(n=150)
    rng = np.random.default_rng(5)
    values = []
    for _ in range(200):
        rows = rng.integers(0, y.size, y.size)
        values.append(NAIVE[name](y[rows], p[rows]))
    low, high = np.quantile(values, [0.05, 0.95])

    got = metrics.bootstrap_ci(name, y, p, n_resamples=200, confidence=0.9, seed=5)

    assert got.estimate == pytest.approx(NAIVE[name](y, p))
    assert (got.low, got.high) == pytest.approx((low, high), abs=1e-12)
    assert got.n_resamples == 200


def test_named_functions_match_evaluate():
    y, p = data()
    for name in metrics.METRICS:
        assert getattr(metrics, name)(y, p) == metrics.evaluate(name, y, p)


def test_bootstrap_defaults_come_from_the_config():
    y, p = data(n=100)
    got = metrics.bootstrap_ci("auc", y, p)
    assert got == metrics.bootstrap_ci("auc", y, p, 1000, 0.95, 26)


def test_one_class_resamples_are_skipped():
    y, p = np.array([0, 0, 0, 1]), np.array([0.1, 0.2, 0.3, 0.4])
    got = metrics.bootstrap_ci("auc", y, p, n_resamples=200)
    assert 0 < got.n_resamples < 200
    assert (got.low, got.estimate, got.high) == (1.0, 1.0, 1.0)


def test_rank_metrics_accept_any_score_but_probability_metrics_do_not():
    y, score = np.array([0, 1, 0, 1]), np.array([1.0, 7.0, 3.0, 35.0])
    assert metrics.auc(y, score) == 1.0
    with pytest.raises(ValueError, match="probabilities"):
        metrics.brier(y, score)


@pytest.mark.parametrize(
    "y, p",
    [
        ([0, 1], [0.1, np.nan]),
        ([0, np.nan], [0.1, 0.2]),
        ([0, 2], [0.1, 0.2]),
        ([0, 1], [0.1]),
        ([], []),
        ([0, 0], [0.1, 0.2]),
    ],
)
def test_bad_input_is_refused(y, p):
    with pytest.raises(ValueError):
        metrics.auc(np.array(y), np.array(p))


def test_unknown_metric_is_refused():
    with pytest.raises(ValueError, match="unknown metric"):
        metrics.evaluate("f1", [0, 1], [0.1, 0.2])


def test_reliability_curve_by_hand_and_bin_edges():
    y = np.array([0, 1, 1, 1, 0])
    p = np.array([0.0, 0.05, 0.1, 1.0, 0.95])
    curve = metrics.reliability_curve(y, p)
    assert curve["bin_low"].tolist() == [0.0, 0.1, 0.9]
    assert curve["count"].tolist() == [2, 1, 2]
    assert curve["mean_predicted"].tolist() == pytest.approx([0.025, 0.1, 0.975])
    assert curve["observed_rate"].tolist() == pytest.approx([0.5, 1.0, 0.5])
    weighted = curve["count"] * (curve["mean_predicted"] - curve["observed_rate"]).abs()
    assert metrics.ece(y, p) == pytest.approx(weighted.sum() / 5)
