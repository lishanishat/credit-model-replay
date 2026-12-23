"""Both evaluation stages on synthetic loans with a planted signal."""

import json

import numpy as np
import pandas as pd
import pytest

from creditreplay import evaluation
from creditreplay.config import load_config, load_features


@pytest.fixture(scope="module")
def loans():
    rng = np.random.default_rng(1)
    n = 6000
    out = pd.DataFrame({name: rng.random(n) for name in load_features()})
    out["sub_grade"] = rng.integers(1, 36, n).astype(float)
    months = pd.date_range("2012-10-01", "2015-12-01", freq="MS")
    out["issue_d"] = rng.choice(months, n)
    risk = 0.02 + 0.006 * out["sub_grade"] + 0.2 * out["dti"]
    out["default"] = pd.array((rng.random(n) < risk).astype(int), dtype="Int8")
    out.loc[out.index[-20:], "default"] = pd.NA
    out["last_pymnt_d"] = out["issue_d"] + pd.DateOffset(months=8)
    out["funded_amnt"] = 1000.0
    paid = out["default"].fillna(1) == 0
    out["total_pymnt"] = np.where(paid, 1150.0, 500.0)
    out["collection_recovery_fee"] = 0.0
    return out


@pytest.fixture(scope="module")
def config():
    small = load_config()
    small["model"]["grid"] = {"n_estimators": [20], "min_child_samples": [50]}
    small["bootstrap"]["n_resamples"] = 30
    return small


@pytest.fixture(scope="module")
def selection(loans, config):
    return evaluation.select(loans, config)


def test_select_never_reads_a_loan_after_the_validation_window(loans, config, selection):
    changed = loans.copy()
    later = changed["issue_d"] >= "2015-07-01"
    changed.loc[later, "default"] = 1
    changed.loc[later, ["dti", "funded_amnt"]] = 999.0
    assert evaluation.select(changed, config) == selection


def test_both_stages_give_json_safe_results(loans, config, selection):
    results = evaluation.test(loans, config, selection)
    json.dumps([selection, results], allow_nan=False)
    assert results["m3_champion"]["approval"][0]["policy"] == "approve_all"
    usable = [v["train_rows"] for v in results["label_delay"]["by_lag_months"].values()]
    assert usable == sorted(usable, reverse=True)  # a longer lag never reveals more


def test_calibration_halves_do_not_share_loans(loans):
    a, b = evaluation.calibration_halves(loans, seed=26)
    assert not set(a.index) & set(b.index)
    assert len(a) + len(b) == len(loans)


def test_label_delay_sees_nothing_from_the_test_period(loans, config):
    delay = evaluation._label_delay(
        loans, loans.head(200).dropna(subset=["default"]), {"n_estimators": 5}, config
    )
    assert delay["as_of"] == "2015-06"
