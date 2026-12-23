"""Leakage: nothing learned after origination may reach a model."""

from pathlib import Path

import pytest

from creditreplay.config import ROOT, load_features
from creditreplay.features import LeakageError, banned_columns, feature_matrix

RAW_COLUMNS = (Path(__file__).parent / "raw_columns.txt").read_text().split()

# Written out separately from BANNED_PATTERNS on purpose, so a typo there is caught.
POST_ORIGINATION_PREFIXES = (
    "total_pymnt",
    "total_rec_",
    "recoveries",
    "collection_recovery_fee",
    "last_",
    "out_prncp",
    "hardship_",
    "settlement_",
    "debt_settlement_",
    "next_pymnt_d",
)


def test_every_post_origination_column_in_the_raw_file_is_banned():
    post = [c for c in RAW_COLUMNS if c.startswith(POST_ORIGINATION_PREFIXES)]
    assert len(post) > 25
    assert banned_columns(post) == post


def test_approved_features_exist_in_the_raw_file_and_none_is_banned():
    features = load_features()
    assert len(features) == len(set(features)) == 25
    assert set(features) <= set(RAW_COLUMNS)
    assert banned_columns(features) == []


def test_matrix_holds_exactly_the_requested_features(raw_loans):
    matrix = feature_matrix(raw_loans, load_features())
    assert list(matrix.columns) == load_features()


@pytest.mark.parametrize(
    "bad", ["recoveries", "last_pymnt_d", "total_rec_int", "hardship_flag", "issue_d"]
)
def test_asking_for_a_banned_column_fails(raw_loans, bad):
    with pytest.raises(LeakageError):
        feature_matrix(raw_loans, ["dti", bad])


def test_asking_for_an_unlisted_column_fails(raw_loans):
    with pytest.raises(LeakageError, match="Not listed"):
        feature_matrix(raw_loans.assign(zip_code="950"), ["dti", "zip_code"])


def test_challenger_drops_lendingclub_outputs():
    challenger = load_features(include_lendingclub=False)
    assert len(challenger) == 21
    assert not {"grade", "sub_grade", "int_rate", "installment"} & set(challenger)


def test_every_feature_is_documented():
    documented = (ROOT / "docs" / "FEATURES.md").read_text()
    assert [f for f in load_features() if f"| `{f}` |" not in documented] == []
