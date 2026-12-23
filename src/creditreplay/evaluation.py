"""M2-M4 in two stages.

select(): every choice (hyperparameters, calibration method, cutoffs). It drops every loan
          issued after the validation window before doing anything else.
test():   applies those frozen choices to the test window. It chooses nothing.

Loans still unresolved at the snapshot have no outcome, so they are dropped and counted.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

from creditreplay import metrics
from creditreplay.bootstrap import paired_bootstrap_auc_diff
from creditreplay.config import load_features
from creditreplay.cutoff import choose_cutoff
from creditreplay.economics import approval_table, net_gain, portfolio_return, swap_set
from creditreplay.labels import known_as_of, label_available_date
from creditreplay.model import fit_calibrator, make_model, sub_grade_score, tune_model
from creditreplay.split import time_split

MATURED = (
    "Outcomes as known at the 2019-03 snapshot, including ones not yet known when the test "
    "period began. An upper bound, not what could have been built at the time."
)
CALIBRATION_CANDIDATES = {
    # name: (which raw model, calibrator or None)
    "unweighted": ("unweighted", None),
    "unweighted_platt": ("unweighted", "platt"),
    "unweighted_isotonic": ("unweighted", "isotonic"),
    "weighted_platt": ("weighted", "platt"),
    "weighted_isotonic": ("weighted", "isotonic"),
}


def _default(loans: pd.DataFrame) -> np.ndarray:
    return loans["default"].to_numpy(dtype="int64")


def _resolved(loans: pd.DataFrame) -> pd.DataFrame:
    return loans[loans["default"].notna()]


def _windows(loans: pd.DataFrame, config: dict) -> dict[str, pd.DataFrame]:
    masks = time_split(loans["issue_d"], config["splits"])
    return {name: _resolved(loans[mask]) for name, mask in masks.items()}


def calibration_halves(valid: pd.DataFrame, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Random halves of the validation window: A calibrates, B picks the cutoff."""
    order = np.random.default_rng(seed).permutation(len(valid))
    half = len(valid) // 2
    return valid.iloc[np.sort(order[:half])], valid.iloc[np.sort(order[half:])]


def _fit(train: pd.DataFrame, params: dict, seed: int, features=None, weight=None):
    model = make_model(features, params, weight, seed)
    return model.fit(train, _default(train))


def _probability(model, loans: pd.DataFrame) -> np.ndarray:
    return model.predict_proba(loans)[:, 1]


def _class_weight(train: pd.DataFrame) -> float:
    y = _default(train)
    return float((y == 0).sum() / (y == 1).sum())


def _probability_scores(y, probability) -> dict:
    return {
        "brier": metrics.brier(y, probability),
        "log_loss": metrics.log_loss(y, probability),
        "ece": metrics.ece(y, probability),
    }


def _cross_fitted(method: str, probability: np.ndarray, y: np.ndarray, folds: int, seed: int):
    """Calibrate each fold with a calibrator fitted on the other folds."""
    out = np.empty_like(probability)
    splitter = StratifiedKFold(folds, shuffle=True, random_state=seed)
    for fit_rows, held_out in splitter.split(probability, y):
        calibrator = fit_calibrator(method, probability[fit_rows], y[fit_rows])
        out[held_out] = calibrator.predict(probability[held_out])
    return out


def _calibrated(name: str, models: dict, fit_on: pd.DataFrame, apply_to: pd.DataFrame):
    which, method = CALIBRATION_CANDIDATES[name]
    probability = _probability(models[which], apply_to)
    if method is None:
        return probability
    calibrator = fit_calibrator(method, _probability(models[which], fit_on), _default(fit_on))
    return calibrator.predict(probability)


def best_f1_cutoff(y: np.ndarray, probability: np.ndarray, candidates: np.ndarray) -> float:
    """Flag a loan as a default when its probability is above the cutoff."""
    scores = []
    for cutoff in candidates:
        flagged = probability > cutoff
        total = flagged.sum() + y.sum()
        scores.append(2 * (flagged & (y == 1)).sum() / total if total else 0.0)
    return float(candidates[int(np.argmax(scores))])


def cutoff_grid(config: dict) -> np.ndarray:
    first, last, step = config["evaluation"]["cutoff_grid"]
    return np.round(np.arange(first, last + step / 2, step), 6)


def policy_at_cutoff(loans: pd.DataFrame, probability: np.ndarray, cutoff: float) -> dict:
    approved = loans[probability <= cutoff]
    return {
        "cutoff": float(cutoff),
        "n_approved": len(approved),
        "approval_rate": len(approved) / len(loans),
        "default_rate": float(approved["default"].astype("float64").mean()),
        "net_return": portfolio_return(approved),
    }


def return_difference(loans: pd.DataFrame, approved: np.ndarray, config: dict) -> dict:
    """Net return of the approved loans minus that of all loans, with a bootstrap interval."""
    gain = net_gain(loans).to_numpy()
    funded = loans["funded_amnt"].to_numpy()

    def difference(rows) -> float:
        kept = rows[approved[rows]]
        return gain[kept].sum() / funded[kept].sum() - gain[rows].sum() / funded[rows].sum()

    rng = np.random.default_rng(config["seed"])
    boot = config["bootstrap"]
    draws = [
        difference(rng.integers(0, len(loans), len(loans))) for _ in range(boot["n_resamples"])
    ]
    tail = (1 - boot["confidence"]) / 2
    low, high = np.quantile(draws, [tail, 1 - tail])
    return {
        "value": float(difference(np.arange(len(loans)))),
        "low": float(low),
        "high": float(high),
    }


def select(loans: pd.DataFrame, config: dict) -> dict:
    """Make every modelling choice without looking past the validation window."""
    seed = config["seed"]
    last_valid = pd.Period(config["splits"]["valid"][1], "M")
    loans = loans[loans["issue_d"].dt.to_period("M") <= last_valid]
    early = {name: config["splits"][name] for name in ("train", "valid")}
    windows = _windows(loans, config | {"splits": early})
    train, valid = windows["train"], windows["valid"]

    first, last = config["tune_window"]
    month = train["issue_d"].dt.to_period("M")
    tune = train[month.between(pd.Period(first, "M"), pd.Period(last, "M"))]
    fit = train[month < pd.Period(first, "M")]

    params, tables = {}, {}
    for name, include in (("with_lendingclub", True), ("without_lendingclub", False)):
        best, table = tune_model(
            fit,
            _default(fit),
            tune,
            _default(tune),
            features=load_features(include_lendingclub=include),
            grid=config["model"]["grid"],
            metric=config["model"]["tune_metric"],
            window=(first, last),
            seed=seed,
        )
        params[name], tables[name] = best, table.to_dict("records")

    models = {
        "unweighted": _fit(train, params["with_lendingclub"], seed),
        "weighted": _fit(train, params["with_lendingclub"], seed, weight=_class_weight(train)),
    }
    half_a, half_b = calibration_halves(valid, seed)
    y_a = _default(half_a)

    comparison = {}
    for name, (which, method) in CALIBRATION_CANDIDATES.items():
        probability = _probability(models[which], half_a)
        if method is not None:
            folds = config["evaluation"]["calibration_folds"]
            probability = _cross_fitted(method, probability, y_a, folds, seed)
        comparison[name] = _probability_scores(y_a, probability)
    chosen = min(comparison, key=lambda name: comparison[name]["log_loss"])

    p_b = _calibrated(chosen, models, half_a, half_b)
    grid = cutoff_grid(config)
    best_return = choose_cutoff(
        p_b,
        net_gain(half_b).to_numpy(),
        half_b["funded_amnt"].to_numpy(),
        grid,
        config["evaluation"]["min_approval_rate"],
    )
    f1 = best_f1_cutoff(_default(half_b), p_b, grid)

    return {
        "rows": {
            "train": len(train),
            "tune": len(tune),
            "fit_before_tune": len(fit),
            "valid": len(valid),
            "calibration_half": len(half_a),
            "cutoff_half": len(half_b),
        },
        "params": params,
        "tuning": tables,
        "scale_pos_weight": _class_weight(train),
        "calibration_on_half_a": comparison,
        "calibration_method": chosen,
        "return_cutoff": best_return,
        "f1_cutoff": f1,
        "cutoffs_on_half_b": {
            "max_return": policy_at_cutoff(half_b, p_b, best_return),
            "f1": policy_at_cutoff(half_b, p_b, f1),
            "approve_all": policy_at_cutoff(half_b, p_b, 1.0),
        },
    }


def _with_intervals(loans: pd.DataFrame, probability: np.ndarray, config: dict) -> dict:
    y = _default(loans)
    boot = config["bootstrap"]
    out = {"n_loans": len(y), "default_rate": float(y.mean())}
    for name in ("auc", "gini", "ks", "pr_auc", "log_loss", "brier"):
        interval = metrics.bootstrap_ci(
            name, y, probability, boot["n_resamples"], boot["confidence"], config["seed"]
        )
        out[name] = {"value": interval.estimate, "low": interval.low, "high": interval.high}
    return out


def _difference(loans: pd.DataFrame, a: np.ndarray, b: np.ndarray, config: dict) -> dict:
    boot = config["bootstrap"]
    diff, low, high = paired_bootstrap_auc_diff(
        _default(loans), a, b, boot["n_resamples"], boot["confidence"], config["seed"]
    )
    return {"value": diff, "low": low, "high": high}


def _random_vs_time(windows, params, time_model, config) -> dict:
    seed = config["seed"]
    pool = pd.concat([windows["train"], windows["valid"], windows["test"]])
    random_train, random_test = train_test_split(
        pool,
        test_size=config["evaluation"]["random_test_size"],
        random_state=seed,
        stratify=_default(pool),
    )
    # Same number of training loans as the out-of-time model, so size is not the difference.
    random_train, _ = train_test_split(
        random_train,
        train_size=len(windows["train"]),
        random_state=seed,
        stratify=_default(random_train),
    )
    random_model = _fit(random_train, params, seed)
    test = windows["test"]
    # loans of the test window that neither model trained on
    shared = test.loc[test.index.intersection(random_test.index)]
    p_random = _probability(random_model, shared)
    p_time = _probability(time_model, shared)
    return {
        "training_loans_each": len(windows["train"]),
        "random_split": _with_intervals(
            random_test, _probability(random_model, random_test), config
        ),
        "out_of_time_matured_labels": _with_intervals(test, _probability(time_model, test), config),
        "same_loans": {
            "n_loans": len(shared),
            "random_split_auc": metrics.auc(_default(shared), p_random),
            "out_of_time_auc": metrics.auc(_default(shared), p_time),
            "difference": _difference(shared, p_random, p_time, config),
        },
    }


def _champion_challenger(test, scores: dict, config) -> dict:
    y = _default(test)
    boot = config["bootstrap"]
    models = {}
    for name, score in scores.items():
        interval = metrics.bootstrap_ci(
            "auc", y, score, boot["n_resamples"], boot["confidence"], config["seed"]
        )
        models[name] = {
            "auc": {"value": interval.estimate, "low": interval.low, "high": interval.high},
            "gini": metrics.gini(y, score),
            "ks": metrics.ks(y, score),
        }
    pairs = (
        ("with_lendingclub", "sub_grade"),
        ("without_lendingclub", "sub_grade"),
        ("with_lendingclub", "without_lendingclub"),
    )
    rates = [config["evaluation"]["approval_rate"], *config["evaluation"]["other_approval_rates"]]
    share = config["evaluation"]["approval_rate"]
    return {
        "labels": MATURED,
        "models": models,
        "auc_differences": {
            f"{a}_minus_{b}": _difference(test, scores[a], scores[b], config) for a, b in pairs
        },
        "approval": approval_table(test, scores, sorted(rates), config["seed"]).to_dict("records"),
        "swap_sets": {
            name: swap_set(test, scores["sub_grade"], scores[name], share, config["seed"]).to_dict(
                "records"
            )
            for name in ("with_lendingclub", "without_lendingclub")
        },
    }


def _calibration_and_cutoffs(test, models, half_a, chosen: str, selection, config) -> dict:
    y = _default(test)
    probabilities = {
        "weighted_uncalibrated": _probability(models["weighted"], test),
        "unweighted_uncalibrated": _probability(models["unweighted"], test),
        "chosen": _calibrated(chosen, models, half_a, test),
    }
    final = probabilities["chosen"]
    approved = final <= selection["return_cutoff"]
    return {
        "labels": MATURED,
        "return_minus_approve_all": return_difference(test, approved, config),
        "method": chosen,
        "scores": {name: _probability_scores(y, p) for name, p in probabilities.items()},
        "mean_predicted": {name: float(p.mean()) for name, p in probabilities.items()},
        "actual_default_rate": float(y.mean()),
        "reliability": {
            name: metrics.reliability_curve(y, p).to_dict("records")
            for name, p in probabilities.items()
        },
        "cutoffs_on_test": {
            "approve_all": policy_at_cutoff(test, final, 1.0),
            "max_return": policy_at_cutoff(test, final, selection["return_cutoff"]),
            "f1": policy_at_cutoff(test, final, selection["f1_cutoff"]),
        },
    }


def _label_delay(loans, test, params, config) -> dict:
    """Train as of the month before the test window, once for each assumed charge-off lag.

    Only loans whose outcome was known by the end of that month may be used. The "matured" row
    trains on the same issue months with every label, as the fair reference. Hyperparameters
    come from select(), which used matured labels, so this is not a full as-of replay (M6).
    """
    first_test_month = pd.Timestamp(f"{config['splits']['test'][0]}-01")
    as_of = first_test_month - pd.DateOffset(months=1)  # nothing from the test period
    start = pd.Timestamp(f"{config['splits']['train'][0]}-01")
    pool = loans[(loans["issue_d"] >= start) & (loans["issue_d"] < first_test_month)]
    y_test = _default(test)

    def score(train: pd.DataFrame) -> dict:
        probability = _probability(_fit(train, params, config["seed"]), test)
        return {
            "train_rows": len(train),
            "share_of_issued_loans_usable": len(train) / len(pool),
            "train_default_rate": float(_default(train).mean()),
            "test_auc": metrics.auc(y_test, probability),
            "test_brier": metrics.brier(y_test, probability),
            "test_mean_predicted": float(probability.mean()),
        }

    lags = {}
    for lag in config["labels"]["sensitivity_lags"]:
        dates = label_available_date(pool["issue_d"], pool["last_pymnt_d"], pool["default"], lag)
        lags[str(lag)] = score(pool[known_as_of(dates, as_of)])
    return {
        "as_of": as_of.strftime("%Y-%m"),
        "loans_issued_before_as_of": len(pool),
        "eventual_default_rate_of_those": float(
            _resolved(pool)["default"].astype("float64").mean()
        ),
        "test_default_rate": float(y_test.mean()),
        "note": "Hyperparameters were tuned on matured labels.",
        "matured_reference": score(_resolved(pool)),
        "by_lag_months": lags,
    }


def test(loans: pd.DataFrame, config: dict, selection: dict) -> dict:
    """Score the test window with the choices made by select(). Chooses nothing."""
    seed = config["seed"]
    windows = _windows(loans, config)
    train, test_loans = windows["train"], windows["test"]
    params = selection["params"]
    models = {
        "unweighted": _fit(train, params["with_lendingclub"], seed),
        "weighted": _fit(
            train, params["with_lendingclub"], seed, weight=selection["scale_pos_weight"]
        ),
    }
    without = _fit(
        train, params["without_lendingclub"], seed, load_features(include_lendingclub=False)
    )
    scores = {
        "sub_grade": sub_grade_score(test_loans),
        "with_lendingclub": _probability(models["unweighted"], test_loans),
        "without_lendingclub": _probability(without, test_loans),
    }
    half_a, _ = calibration_halves(windows["valid"], seed)
    in_window = time_split(loans["issue_d"], config["splits"])["test"]
    return {
        "test_window": {
            "issued": int(in_window.sum()),
            "unresolved_dropped": int(in_window.sum()) - len(test_loans),
        },
        "m2_split": _random_vs_time(
            windows, params["with_lendingclub"], models["unweighted"], config
        ),
        "m3_champion": _champion_challenger(test_loans, scores, config),
        "m4_calibration": _calibration_and_cutoffs(
            test_loans, models, half_a, selection["calibration_method"], selection, config
        ),
        "label_delay": _label_delay(loans, test_loans, params["with_lendingclub"], config),
    }
