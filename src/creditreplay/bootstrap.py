"""Paired bootstrap for the difference between two AUCs. (written by Lisha, M3)"""

import numpy as np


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

    Hints: np.random.default_rng(seed).integers, roc_auc_score, np.quantile.
    """
    raise NotImplementedError("Lisha writes this in M3")
