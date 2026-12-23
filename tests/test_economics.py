"""Hand-checked money arithmetic on a few invented loans."""

import numpy as np
import pandas as pd
import pytest

from creditreplay import economics

LOANS = pd.DataFrame(
    {
        "funded_amnt": [100.0, 1000.0, 200.0, 700.0],
        "total_pymnt": [110.0, 1100.0, 80.0, 770.0],
        "collection_recovery_fee": [0.0, 0.0, 20.0, 0.0],
        "default": pd.array([0, 0, 1, 0], dtype="Int8"),
    },
    index=[7, 3, 9, 1],
)


def test_gain_and_returns():
    assert economics.net_gain(LOANS).tolist() == [10.0, 100.0, -140.0, 70.0]
    assert economics.net_return(LOANS).tolist() == pytest.approx([0.1, 0.1, -0.7, 0.1])
    assert economics.portfolio_return(LOANS) == pytest.approx(40 / 2000)
    assert np.isnan(economics.portfolio_return(LOANS.iloc[:0]))


def test_missing_money_is_refused():
    with pytest.raises(ValueError):
        economics.net_gain(LOANS.assign(total_pymnt=np.nan))


def test_approves_the_lowest_scores():
    got = economics.approve_safest(np.array([0.4, 0.1, 0.3, 0.2]), 0.5)
    assert got.tolist() == [False, True, False, True]


def test_ties_are_random_but_repeatable_and_nested():
    score = np.repeat([1.0, 2.0], [10, 1000])
    half = economics.approve_safest(score, 0.5, seed=1)
    assert half.sum() == 505 and half[:10].all()
    np.testing.assert_array_equal(half, economics.approve_safest(score, 0.5, seed=1))
    assert (half != economics.approve_safest(score, 0.5, seed=2)).any()
    # Not simply the first rows of the tie.
    assert half[-100:].any() and not half[10:110].all()
    assert (economics.approve_safest(score, 0.7, seed=1) | ~half).all()


def test_count_rounds_half_up_and_covers_the_ends():
    score = np.arange(5.0)
    assert economics.approve_safest(score, 0.5).sum() == 3
    assert economics.approve_safest(score, 0.0).sum() == 0
    assert economics.approve_safest(score, 1.0).all()


@pytest.mark.parametrize("score, share", [([0.1, np.nan], 0.5), ([0.1, 0.2], 1.5)])
def test_bad_approval_input_is_refused(score, share):
    with pytest.raises(ValueError):
        economics.approve_safest(np.array(score), share)


def test_approval_table_has_the_baseline_and_hand_checked_rows():
    table = economics.approval_table(LOANS, {"model": [1, 2, 4, 3]}, [0.5, 0.75])
    assert table["policy"].tolist() == ["approve_all", "model", "model"]
    assert table["n_loans"].tolist() == [4, 2, 3]
    assert table["default_rate"].tolist() == pytest.approx([0.25, 0.0, 0.0])
    assert table["net_return"].tolist() == pytest.approx([0.02, 0.1, 0.1])


def test_swap_set_groups_partition_the_loans():
    table = economics.swap_set(LOANS, [1, 2, 3, 4], [1, 3, 2, 4], share=0.5).set_index("group")
    assert table["n_loans"].to_dict() == {
        "approved_by_both": 1,
        "swapped_in": 1,
        "swapped_out": 1,
        "rejected_by_both": 1,
    }
    assert table.loc["swapped_in", "default_rate"] == 1.0
    assert table.loc["swapped_in", "net_return"] == pytest.approx(-0.7)
    assert table.loc["swapped_out", "net_return"] == pytest.approx(0.1)
    assert table["funded_amnt"].sum() == LOANS["funded_amnt"].sum()


def test_unresolved_loans_and_wrong_lengths_are_refused():
    unresolved = LOANS.assign(default=pd.array([0, pd.NA, 1, 0], dtype="Int8"))
    with pytest.raises(ValueError, match="resolved"):
        economics.approval_table(unresolved, {}, [])
    with pytest.raises(ValueError, match="resolved"):
        economics.swap_set(unresolved, [1, 2, 3, 4], [1, 2, 3, 4], 0.5)
    with pytest.raises(ValueError):
        economics.approval_table(LOANS, {"model": [1, 2]}, [0.5])
    with pytest.raises(ValueError):
        economics.swap_set(LOANS, [1, 2, 3, 4], [1], 0.5)
