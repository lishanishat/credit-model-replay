"""Models and calibration on invented loans with a known signal."""

import numpy as np
import pandas as pd
import pytest

from creditreplay import model
from creditreplay.config import load_config, load_features
from creditreplay.features import LeakageError

SMALL = {"n_estimators": 20, "min_child_samples": 20, "num_leaves": 7}


def invented(n=1500, seed=0, months=("2013-01", "2013-06")):
    rng = np.random.default_rng(seed)
    loans = pd.DataFrame({name: rng.random(n) for name in load_features()})
    loans["sub_grade"] = rng.integers(1, 36, n).astype("float64")
    loans.loc[::7, "dti"] = np.nan
    loans["issue_d"] = pd.to_datetime(rng.choice(months, n), format="%Y-%m")
    risk = -3 + 0.07 * loans["sub_grade"] + 1.5 * loans["revol_util"]
    default = pd.Series(rng.binomial(1, 1 / (1 + np.exp(-risk))), dtype="Int8")
    return loans, default


def fitted(**kwargs):
    loans, default = invented()
    pipeline = model.make_model(params=SMALL, **kwargs)
    return pipeline.fit(loans, default.astype(int)), loans


def test_model_uses_exactly_the_approved_features_and_ignores_the_rest():
    pipeline, loans = fitted()
    assert pipeline.named_steps["model"].feature_name_ == load_features()
    before = pipeline.predict_proba(loans)[:, 1]
    after = pipeline.predict_proba(loans.assign(total_pymnt=1.0, default=1))[:, 1]
    np.testing.assert_array_equal(before, after)


def test_banned_feature_is_refused_before_fitting():
    with pytest.raises(LeakageError):
        model.make_model(features=["dti", "recoveries"])


def test_same_seed_same_predictions():
    params = SMALL | {"subsample": 0.7, "subsample_freq": 1, "colsample_bytree": 0.7}
    loans, default = invented()
    runs = [
        model.make_model(params=params).fit(loans, default.astype(int)).predict_proba(loans)
        for _ in range(2)
    ]
    np.testing.assert_array_equal(*runs)
    assert runs[0].shape == (len(loans), 2)


def test_scale_pos_weight_raises_predicted_risk():
    plain, loans = fitted()
    weighted, _ = fitted(scale_pos_weight=5.0)
    assert weighted.predict_proba(loans)[:, 1].mean() > plain.predict_proba(loans)[:, 1].mean()


def windows():
    fit = invented(months=("2013-01", "2014-06"))
    tune = invented(seed=1, months=("2014-07", "2014-12"))
    return (*fit, *tune)


def test_tuning_picks_the_best_row_and_repeats():
    grid = {"n_estimators": [1, 30], "min_child_samples": [20], "num_leaves": [7]}
    best, table = model.tune_model(*windows(), grid=grid)
    assert len(table) == 2
    assert best["n_estimators"] == table.loc[table["auc"].idxmax(), "n_estimators"]
    again, _ = model.tune_model(*windows(), grid=grid)
    assert again == best


def test_lower_is_better_for_log_loss():
    grid = {"n_estimators": [1, 30], "min_child_samples": [20]}
    best, table = model.tune_model(*windows(), grid=grid, metric="log_loss")
    assert best["n_estimators"] == table.loc[table["log_loss"].idxmin(), "n_estimators"]


def test_tuning_refuses_loans_outside_its_windows():
    fit, fit_y, tune, tune_y = windows()
    later, later_y = invented(months=("2015-07",))
    with pytest.raises(ValueError, match="tune_loans"):
        model.tune_model(fit, fit_y, later, later_y)
    with pytest.raises(ValueError, match="fit_loans"):
        model.tune_model(tune, tune_y, tune, tune_y)


def test_configured_grid_is_small_and_accepted_by_lightgbm():
    config = load_config()["model"]
    assert np.prod([len(v) for v in config["grid"].values()]) <= 16
    known = model.make_model().named_steps["model"].get_params()
    assert set(config["grid"]) <= set(known)


def test_champion_ranks_like_sub_grade():
    loans, default = invented()
    champion = model.make_champion().fit(loans, default.astype(int))
    probability = champion.predict_proba(loans)[:, 1]
    score = model.sub_grade_score(loans)
    np.testing.assert_array_equal(score, loans["sub_grade"])
    np.testing.assert_array_equal(
        probability[np.argsort(score, kind="stable")], np.sort(probability)
    )


def test_champion_score_refuses_missing_sub_grade():
    with pytest.raises(ValueError):
        model.sub_grade_score(pd.DataFrame({"sub_grade": [1.0, np.nan]}))


@pytest.mark.parametrize("method", ["isotonic", "platt"])
def test_calibration_repairs_inflated_probabilities(method):
    rng = np.random.default_rng(3)
    truth = rng.uniform(0.05, 0.4, 20_000)
    default = rng.binomial(1, truth)
    raw = np.sqrt(truth)  # far too high
    calibrator = model.fit_calibrator(method, raw[:10_000], default[:10_000])
    got = calibrator.predict(raw[10_000:])
    assert np.abs(got - truth[10_000:]).mean() < 0.02
    assert ((got >= 0) & (got <= 1)).all()
    assert (np.diff(got[np.argsort(raw[10_000:])]) >= -1e-12).all()


def test_unknown_calibration_method_is_refused():
    with pytest.raises(ValueError):
        model.fit_calibrator("beta", [0.1, 0.2], [0, 1])
