"""Choose the approve/reject cutoff by money, not F1. (written by Lisha, M4)"""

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
    raise NotImplementedError("Lisha writes this in M4")
