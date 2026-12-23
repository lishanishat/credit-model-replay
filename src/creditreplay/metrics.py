"""Ranking and probability metrics, with a bootstrap interval for one model.

Higher scores mean riskier, and y is 1 for a default. AUC, Gini, KS and PR-AUC only use the
order of the scores. Log loss, Brier and ECE need probabilities between 0 and 1.

Every metric is computed from per-row weights. A bootstrap resample is then just "how many
times was each loan drawn", so the scores are sorted once instead of once per resample.
"""

from collections.abc import Callable
from typing import NamedTuple

import numpy as np
import pandas as pd

from creditreplay.config import load_config

N_BINS = 10
RANK_METRICS = ("auc", "gini", "ks", "pr_auc")
PROBABILITY_METRICS = ("log_loss", "brier", "ece")
METRICS = RANK_METRICS + PROBABILITY_METRICS

# Takes one weight per row and returns the metric, or NaN if it is undefined.
WeightedMetric = Callable[[np.ndarray], float]


class Interval(NamedTuple):
    estimate: float  # on the data as it is, not the mean of the resamples
    low: float
    high: float
    n_resamples: int  # resamples used: those where the metric was defined


def _check(y, score, probability: bool) -> tuple[np.ndarray, np.ndarray]:
    if pd.isna(y).any() or pd.isna(score).any():
        raise ValueError("y and score must not have missing values")
    y = np.asarray(y, dtype="float64")
    score = np.asarray(score, dtype="float64")
    if y.ndim != 1 or y.shape != score.shape or y.size == 0:
        raise ValueError("y and score must be non-empty, one-dimensional and the same length")
    if not np.isin(y, (0.0, 1.0)).all():
        raise ValueError("y must hold only 0 and 1")
    if probability and not ((score >= 0) & (score <= 1)).all():
        raise ValueError("this metric needs probabilities between 0 and 1")
    return y, score


def _rank_metric(name: str, y: np.ndarray, score: np.ndarray) -> WeightedMetric:
    order = np.argsort(score, kind="stable")
    ranked = score[order]
    # Where each run of tied scores starts; tied loans are counted together.
    starts = np.flatnonzero(np.r_[True, ranked[1:] != ranked[:-1]])
    positive = y[order]

    def compute(weights: np.ndarray) -> float:
        w = weights[order]
        everyone = np.add.reduceat(w, starts)
        bad = np.add.reduceat(w * positive, starts)
        good = everyone - bad
        n_bad, n_good = bad.sum(), good.sum()
        if n_bad == 0 or n_good == 0:
            return np.nan
        if name in ("auc", "gini"):
            # Each (default, repaid) pair counts 1 if ranked correctly and 1/2 if tied.
            auc = np.dot(bad, np.cumsum(good) - 0.5 * good) / (n_bad * n_good)
            return float(auc if name == "auc" else 2 * auc - 1)
        if name == "ks":
            return float(np.abs(np.cumsum(bad) / n_bad - np.cumsum(good) / n_good).max())
        # Average precision, walking from the riskiest score down.
        found = np.cumsum(bad[::-1])
        flagged = np.cumsum(everyone[::-1])
        precision = np.divide(found, flagged, out=np.zeros_like(found), where=flagged > 0)
        return float(np.dot(bad[::-1], precision) / n_bad)

    return compute


def _bin_index(probability: np.ndarray) -> np.ndarray:
    """Equal-width bins [0, 0.1), [0.1, 0.2), ..., [0.9, 1.0]; 1.0 goes in the last one."""
    return np.minimum((probability * N_BINS).astype(int), N_BINS - 1)


def _probability_metric(name: str, y: np.ndarray, probability: np.ndarray) -> WeightedMetric:
    if name == "ece":
        bins = _bin_index(probability)
        error = probability - y

        # Per bin, |mean predicted - observed rate| x share of rows = |sum of errors| / rows.
        def compute(weights: np.ndarray) -> float:
            sums = np.bincount(bins, weights=weights * error, minlength=N_BINS)
            return float(np.abs(sums).sum() / weights.sum())

        return compute

    if name == "brier":
        loss = (probability - y) ** 2
    else:
        eps = np.finfo("float64").eps  # keeps log(0) finite, as scikit-learn does
        p = np.clip(probability, eps, 1 - eps)
        loss = -(y * np.log(p) + (1 - y) * np.log1p(-p))

    def compute(weights: np.ndarray) -> float:
        return float(np.dot(weights, loss) / weights.sum())

    return compute


def _weighted_metric(name: str, y, score) -> tuple[WeightedMetric, int]:
    if name not in METRICS:
        raise ValueError(f"unknown metric {name!r}; choose from {METRICS}")
    probability = name in PROBABILITY_METRICS
    y, score = _check(y, score, probability)
    build = _probability_metric if probability else _rank_metric
    return build(name, y, score), y.size


def evaluate(name: str, y, score) -> float:
    """One metric on the data as it is. Raises if AUC and friends see only one class."""
    compute, n = _weighted_metric(name, y, score)
    value = compute(np.ones(n))
    if np.isnan(value):
        raise ValueError(f"{name} needs both defaults and repaid loans")
    return value


def auc(y, score) -> float:
    return evaluate("auc", y, score)


def gini(y, score) -> float:
    return evaluate("gini", y, score)


def ks(y, score) -> float:
    """Largest gap between the score distributions of defaulted and repaid loans."""
    return evaluate("ks", y, score)


def pr_auc(y, score) -> float:
    """Average precision (a step-wise area, with no interpolation between points)."""
    return evaluate("pr_auc", y, score)


def log_loss(y, probability) -> float:
    return evaluate("log_loss", y, probability)


def brier(y, probability) -> float:
    return evaluate("brier", y, probability)


def ece(y, probability) -> float:
    """Expected calibration error over 10 equal-width probability bins."""
    return evaluate("ece", y, probability)


def reliability_curve(y, probability) -> pd.DataFrame:
    """One row per non-empty bin: bin_low, bin_high, count, mean_predicted, observed_rate."""
    y, probability = _check(y, probability, probability=True)
    bins = _bin_index(probability)
    count = np.bincount(bins, minlength=N_BINS)
    used = np.flatnonzero(count)
    return pd.DataFrame(
        {
            "bin_low": used / N_BINS,
            "bin_high": (used + 1) / N_BINS,
            "count": count[used],
            "mean_predicted": np.bincount(bins, probability, N_BINS)[used] / count[used],
            "observed_rate": np.bincount(bins, y, N_BINS)[used] / count[used],
        }
    )


def bootstrap_ci(
    name: str,
    y,
    score,
    n_resamples: int | None = None,
    confidence: float | None = None,
    seed: int | None = None,
) -> Interval:
    """Percentile bootstrap interval for one metric of one model.

    Each resample draws as many loans as there are, with replacement. Anything left as None
    comes from configs/base.yaml. AUC-type metrics skip a resample with only one class.
    This describes one model; it is not a test of the difference between two.
    """
    config = load_config()
    n_resamples = config["bootstrap"]["n_resamples"] if n_resamples is None else n_resamples
    confidence = config["bootstrap"]["confidence"] if confidence is None else confidence
    seed = config["seed"] if seed is None else seed

    compute, n = _weighted_metric(name, y, score)
    estimate = evaluate(name, y, score)
    rng = np.random.default_rng(seed)
    values = np.empty(n_resamples)
    for i in range(n_resamples):
        values[i] = compute(np.bincount(rng.integers(0, n, n), minlength=n).astype("float64"))
    values = values[~np.isnan(values)]
    tail = (1 - confidence) / 2
    low, high = np.quantile(values, [tail, 1 - tail])
    return Interval(estimate, float(low), float(high), values.size)
