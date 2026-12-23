"""The LightGBM challenger, the sub-grade champion and probability calibration.

Both models are scikit-learn pipelines that take the whole loan table and pick their own
columns through feature_matrix(), so no other column can reach them. Nothing is imputed or
encoded: cleaning already made every feature numeric, and LightGBM handles NaN itself.

The target passed to fit must be 0 or 1. Choose which loans are resolved, and known by the
training date, before calling anything here.
"""

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import ParameterGrid
from sklearn.pipeline import Pipeline

from creditreplay.config import load_config, load_features
from creditreplay.features import feature_matrix
from creditreplay.metrics import evaluate

CHAMPION_FEATURE = "sub_grade"


class FeatureSelector(TransformerMixin, BaseEstimator):
    """First pipeline step: keep only approved features (see features.py)."""

    def __init__(self, features: list[str]):
        self.features = features

    def fit(self, X: pd.DataFrame, y=None):
        feature_matrix(X, self.features)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return feature_matrix(X, self.features)

    def __sklearn_is_fitted__(self) -> bool:
        return True


def make_model(
    features: list[str] | None = None,
    params: dict | None = None,
    scale_pos_weight: float | None = None,
    seed: int | None = None,
) -> Pipeline:
    """An unfitted LightGBM pipeline.

    features defaults to every approved feature. scale_pos_weight above 1 weights defaults
    more heavily, which inflates the predicted probabilities: calibrate before reading them
    as probabilities.
    """
    features = load_features() if features is None else list(features)
    feature_matrix(pd.DataFrame(columns=features), features)  # fail now, not at fit time
    extra = {} if scale_pos_weight is None else {"scale_pos_weight": scale_pos_weight}
    classifier = LGBMClassifier(
        random_state=load_config()["seed"] if seed is None else seed,
        deterministic=True,
        force_row_wise=True,
        verbosity=-1,
        **extra,
        **(params or {}),
    )
    return Pipeline([("features", FeatureSelector(features)), ("model", classifier)])


def _months(loans: pd.DataFrame) -> pd.Series:
    return loans["issue_d"].dt.strftime("%Y-%m")


def tune_model(
    fit_loans: pd.DataFrame,
    fit_default: pd.Series,
    tune_loans: pd.DataFrame,
    tune_default: pd.Series,
    features: list[str] | None = None,
    grid: dict[str, list] | None = None,
    metric: str | None = None,
    window: tuple[str, str] | None = None,
    scale_pos_weight: float | None = None,
    seed: int | None = None,
) -> tuple[dict, pd.DataFrame]:
    """Pick hyperparameters by fitting on fit_loans and scoring on tune_loans.

    To stop later data from choosing the model, tune_loans must be issued inside the tuning
    window and fit_loans before it. Returns (best parameters, one row per combination).
    A tie goes to the combination listed first. Grid, metric and window default to the config.
    """
    config = load_config()
    grid = config["model"]["grid"] if grid is None else grid
    metric = config["model"]["tune_metric"] if metric is None else metric
    first, last = config["tune_window"] if window is None else window
    if not _months(tune_loans).between(first, last).all():
        raise ValueError(f"tune_loans must all be issued from {first} to {last}")
    if not (_months(fit_loans) < first).all():
        raise ValueError(f"fit_loans must all be issued before {first}")

    combinations = list(ParameterGrid(grid))
    scores = []
    for params in combinations:
        model = make_model(features, params, scale_pos_weight, seed)
        model.fit(fit_loans, np.asarray(fit_default, dtype="int64"))
        scores.append(evaluate(metric, tune_default, model.predict_proba(tune_loans)[:, 1]))
    pick = np.argmin if metric in ("log_loss", "brier", "ece") else np.argmax
    table = pd.DataFrame([{**p, metric: s} for p, s in zip(combinations, scores, strict=True)])
    return combinations[int(pick(scores))], table


def sub_grade_score(loans: pd.DataFrame) -> np.ndarray:
    """LendingClub's sub-grade as a risk score: 1 (A1, safest) to 35 (G5, riskiest)."""
    score = feature_matrix(loans, [CHAMPION_FEATURE])[CHAMPION_FEATURE]
    if score.isna().any():
        raise ValueError("some loans have no sub_grade")
    return score.to_numpy(dtype="float64")


def make_champion() -> Pipeline:
    """Logistic regression on sub_grade alone, to turn the champion into probabilities.

    Fit it on training loans only. With a positive slope it ranks loans exactly as
    sub_grade_score does, so ranking metrics are the same for both.
    """
    return Pipeline(
        [
            ("features", FeatureSelector([CHAMPION_FEATURE])),
            ("model", LogisticRegression(C=np.inf, max_iter=1000)),
        ]
    )


def _logit(probability: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(probability, dtype="float64"), 1e-12, 1 - 1e-12)
    return np.log(p / (1 - p)).reshape(-1, 1)


class IsotonicCalibrator:
    """Non-decreasing step function from raw to calibrated probability.

    It can output exactly 0 or 1, which makes log loss very large if such a loan goes the
    other way, and it merges neighbouring scores into ties.
    """

    def __init__(self, probability, default):
        self._model = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
        self._model.fit(
            np.asarray(probability, dtype="float64"), np.asarray(default, dtype="float64")
        )

    def predict(self, probability) -> np.ndarray:
        return self._model.predict(np.asarray(probability, dtype="float64"))


class PlattCalibrator:
    """Logistic curve fitted to the log-odds of the raw probability.

    Unlike Platt's original method it does not smooth the 0/1 targets.
    """

    def __init__(self, probability, default):
        self._model = LogisticRegression(C=np.inf, max_iter=1000)
        self._model.fit(_logit(probability), np.asarray(default, dtype="int64"))

    def predict(self, probability) -> np.ndarray:
        return self._model.predict_proba(_logit(probability))[:, 1]


CALIBRATORS = {"isotonic": IsotonicCalibrator, "platt": PlattCalibrator}


def fit_calibrator(method: str, probability, default) -> IsotonicCalibrator | PlattCalibrator:
    """Fit "isotonic" or "platt" on a calibration set the model was not trained on."""
    if method not in CALIBRATORS:
        raise ValueError(f"method must be one of {tuple(CALIBRATORS)}")
    return CALIBRATORS[method](probability, default)
