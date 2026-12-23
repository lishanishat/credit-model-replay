"""Choose the approve/reject cutoff by money, not F1."""

import numpy as np


def choose_cutoff(
    prob_default: np.ndarray,
    net_gain: np.ndarray,
    funded_amnt: np.ndarray,
    candidates: np.ndarray,
    min_approval_rate: float,
) -> float:
    """Return the candidate with the highest net return per dollar funded.

    A loan is approved when prob_default <= cutoff.
    Net return per dollar = sum(net_gain) / sum(funded_amnt) over approved loans.
    Ignore candidates that approve less than min_approval_rate of loans; otherwise the
    "best" cutoff could approve a handful of lucky loans. On a tie, take the higher cutoff.
    Raise ValueError if no candidate qualifies.
    """
    best_return, best_cutoff = -np.inf, None
    for cutoff in np.sort(candidates):
        approved = prob_default <= cutoff
        if not approved.any() or approved.mean() < min_approval_rate:
            continue
        net_return = net_gain[approved].sum() / funded_amnt[approved].sum()
        if net_return >= best_return:  # ascending order, so a tie moves to the higher cutoff
            best_return, best_cutoff = net_return, float(cutoff)
    if best_cutoff is None:
        raise ValueError("no cutoff approves enough loans")
    return best_cutoff
