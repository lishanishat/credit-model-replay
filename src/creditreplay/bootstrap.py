"""Paired bootstrap for the difference between two AUCs."""

import numpy as np
from sklearn.metrics import roc_auc_score


def paired_bootstrap_auc_diff(
    y: np.ndarray,
    score_a: np.ndarray,
    score_b: np.ndarray,
    n_resamples: int = 1000,
    confidence: float = 0.95,
    seed: int = 26,
) -> tuple[float, float, float]:
    """Return (AUC_a - AUC_b on the full data, interval low, interval high).

    "Paired" means each resample draws one set of loans and scores BOTH models on it.
    Higher scores mean riskier. Skip a resample that contains only one class.

    """
    y, score_a, score_b = np.asarray(y), np.asarray(score_a), np.asarray(score_b)
    estimate = roc_auc_score(y, score_a) - roc_auc_score(y, score_b)
    rng = np.random.default_rng(seed)
    differences = []
    for _ in range(n_resamples):
        rows = rng.integers(0, len(y), len(y))  # loans drawn with replacement
        drawn = y[rows]
        if drawn.min() == drawn.max():  # AUC needs both a default and a repaid loan
            continue
        # the same drawn loans score both models, so luck in the draw cancels out
        differences.append(
            roc_auc_score(drawn, score_a[rows]) - roc_auc_score(drawn, score_b[rows])
        )
    tail = (1 - confidence) / 2
    low, high = np.quantile(differences, [tail, 1 - tail])
    return float(estimate), float(low), float(high)
