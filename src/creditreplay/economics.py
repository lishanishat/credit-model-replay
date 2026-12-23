"""What a lending policy would have earned on loans whose outcome is known.

Net gain of a loan = total_pymnt - collection_recovery_fee - funded_amnt, in dollars.
Net return per dollar = sum of net gain / sum of funded_amnt, so large loans count more.
It is not annualised and ignores when the payments arrived.

Every loan passed in must be resolved (default is 0 or 1): the payments of a loan that is
still running are incomplete. Loans rejected by LendingClub are not in the data, so these
results only compare policies within accepted loans.
"""

import numpy as np
import pandas as pd

from creditreplay.config import load_config

MONEY = ["total_pymnt", "collection_recovery_fee", "funded_amnt"]


def net_gain(loans: pd.DataFrame) -> pd.Series:
    """Dollars gained (negative: lost) on each loan."""
    if loans[MONEY].isna().any().any():
        raise ValueError(f"missing values in {MONEY}")
    return loans["total_pymnt"] - loans["collection_recovery_fee"] - loans["funded_amnt"]


def net_return(loans: pd.DataFrame) -> pd.Series:
    """Net return per dollar of each loan."""
    if not (loans["funded_amnt"] > 0).all():
        raise ValueError("funded_amnt must be positive")
    return net_gain(loans) / loans["funded_amnt"]


def portfolio_return(loans: pd.DataFrame) -> float:
    """Net return per dollar of the loans taken together; NaN if there are none."""
    funded = loans["funded_amnt"].sum()
    return float(net_gain(loans).sum() / funded) if funded else float("nan")


def approve_safest(score, share: float, seed: int | None = None) -> np.ndarray:
    """Boolean mask approving the share of loans with the lowest risk score.

    The number approved is share x number of loans, rounded to the nearest whole loan (a
    half rounds up). Loans tied on score are ordered at random using the seed (the config
    seed if None), so a tie at the boundary is split without favouring any row. The same
    scores in the same row order give the same mask, and a larger share approves a
    superset of a smaller one.
    """
    if pd.isna(score).any():
        raise ValueError("score must not have missing values")
    if not 0 <= share <= 1:
        raise ValueError("share must be between 0 and 1")
    score = np.asarray(score, dtype="float64")
    rng = np.random.default_rng(load_config()["seed"] if seed is None else seed)
    order = np.lexsort((rng.permutation(score.size), score))  # score first, then the draw
    approved = np.zeros(score.size, dtype=bool)
    approved[order[: int(np.floor(share * score.size + 0.5))]] = True
    return approved


def _check_resolved(loans: pd.DataFrame) -> None:
    if not loans["default"].isin([0, 1]).all():
        raise ValueError("every loan must be resolved: default must be 0 or 1")


def _summary(loans: pd.DataFrame, chosen: np.ndarray) -> dict:
    group = loans.loc[chosen]
    return {
        "n_loans": len(group),
        "share_of_loans": len(group) / len(loans),
        "funded_amnt": float(group["funded_amnt"].sum()),
        "default_rate": float(group["default"].astype("float64").mean()),
        "net_return": portfolio_return(group),
    }


def approval_table(
    loans: pd.DataFrame, scores: dict, shares: list[float], seed: int | None = None
) -> pd.DataFrame:
    """Default rate and net return of the approved loans for each score and approval share.

    scores maps a policy name to one risk score per loan, in row order. The first row is the
    "approve_all" baseline. A group with no loans has NaN rates.
    """
    _check_resolved(loans)
    rows = [{"policy": "approve_all", **_summary(loans, np.ones(len(loans), dtype=bool))}]
    for name, score in scores.items():
        if len(score) != len(loans):
            raise ValueError(f"score {name!r} does not have one value per loan")
        for share in shares:
            rows.append({"policy": name, **_summary(loans, approve_safest(score, share, seed))})
    return pd.DataFrame(rows)


def swap_set(
    loans: pd.DataFrame, champion, challenger, share: float, seed: int | None = None
) -> pd.DataFrame:
    """Where two scores disagree when each approves the same share of loans.

    "swapped_in" loans are approved by the challenger only, "swapped_out" by the champion
    only. A group with no loans has NaN rates.
    """
    _check_resolved(loans)
    if not len(champion) == len(challenger) == len(loans):
        raise ValueError("each score needs one value per loan")
    old = approve_safest(champion, share, seed)
    new = approve_safest(challenger, share, seed)
    groups = {
        "approved_by_both": old & new,
        "swapped_in": ~old & new,
        "swapped_out": old & ~new,
        "rejected_by_both": ~old & ~new,
    }
    return pd.DataFrame([{"group": g, **_summary(loans, mask)} for g, mask in groups.items()])
