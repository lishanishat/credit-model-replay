"""Check the numbers claimed by the team repo and the older fork against code.

Needs the two model files, so it is not part of `make all`:
    make check-references

This rebuilds their data steps from the raw file only closely enough to test their claims.
Nothing here feeds this project's own models.
"""

import sys
from pathlib import Path

import lightgbm as lgb
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from creditreplay.clean import EMP_LENGTH, read_raw
from creditreplay.config import ROOT, load_config, load_features
from creditreplay.results import record

# The row count printed in both repos' committed notebook output.
ROWS_IN_THEIR_FILE = 1_457_392
DEFAULTED = {"Charged Off", "Default", "Does not meet the credit policy. Status:Charged Off"}
PAID = {"Fully Paid", "Does not meet the credit policy. Status:Fully Paid"}


def their_features(raw: pd.DataFrame) -> pd.DataFrame:
    """Resolved loans with their encodings and whole-data median filling."""
    loans = raw[raw["loan_status"].isin(DEFAULTED | PAID).fillna(False)]
    out = pd.DataFrame(index=loans.index)
    for name in load_features():
        if name == "grade":
            out[name] = loans[name].map({g: i for i, g in enumerate("ABCDEFG", 1)})
        elif name == "sub_grade":
            out[name] = loans[name].map(
                {f"{g}{n}": i * 5 + n for i, g in enumerate("ABCDEFG") for n in range(1, 6)}
            )
        elif name == "emp_length":
            out[name] = loans[name].map(EMP_LENGTH)
        elif name in ("int_rate", "revol_util"):
            out[name] = pd.to_numeric(loans[name].str.strip().str.rstrip("%"))
        else:
            out[name] = loans[name]
    out = out.astype("float64")
    out = out.fillna(out.median())
    out["default"] = loans["loan_status"].isin(DEFAULTED).astype(int)
    out["issue_year"] = loans["issue_d"].str[-4:].astype("float64")
    return out


def split(data: pd.DataFrame, columns: list[str]):
    """Their split, with the columns in their order: LightGBM and the forest depend on it."""
    return train_test_split(
        data[columns], data["default"], test_size=0.30, random_state=26, stratify=data["default"]
    )


def scores(y, probability, threshold: float) -> dict:
    flagged = probability >= threshold
    return {
        "auc": float(roc_auc_score(y, probability)),
        "precision": float(precision_score(y, flagged)),
        "recall": float(recall_score(y, flagged)),
        "f1": float(f1_score(y, flagged)),
        "threshold": threshold,
    }


def best_f1_threshold(y, probability) -> float:
    """The notebook's sweep: 0.25, 0.30, ..., 0.60."""
    sweep = [round(0.25 + 0.05 * i, 2) for i in range(8)]
    return max(sweep, key=lambda t: f1_score(y, probability >= t))


def training_rows(model: lgb.Booster) -> int:
    """A saved LightGBM model records how many rows reached the root of its first tree."""
    return int(model.dump_model()["tree_info"][0]["tree_structure"]["internal_count"])


def retrain(sample: pd.DataFrame, columns: list[str]) -> dict:
    """The fork's three models with the settings written in its notebook."""
    X_train, X_test, y_train, y_test = split(sample, columns)
    scaler = StandardScaler()
    logistic = SGDClassifier(
        loss="log_loss", class_weight="balanced", random_state=26, max_iter=1000, tol=1e-4
    ).fit(scaler.fit_transform(X_train), y_train)
    forest = RandomForestClassifier(
        n_estimators=100, max_depth=10, class_weight="balanced", random_state=26, n_jobs=-1
    ).fit(X_train, y_train)
    boosted = lgb.LGBMClassifier(
        n_estimators=500, learning_rate=0.05, max_depth=8, num_leaves=63, min_child_samples=20,
        scale_pos_weight=(y_train == 0).sum() / (y_train == 1).sum(), random_state=26, verbose=-1,
    ).fit(X_train, y_train)  # fmt: skip
    probabilities = {
        "logistic_regression": logistic.predict_proba(scaler.transform(X_test))[:, 1],
        "random_forest": forest.predict_proba(X_test)[:, 1],
        "lightgbm": boosted.predict_proba(X_test)[:, 1],
    }
    out = {name: scores(y_test, p, 0.5) for name, p in probabilities.items()}
    out["lightgbm_at_0_45"] = scores(y_test, probabilities["lightgbm"], 0.45)
    out["lightgbm_best_f1_threshold"] = best_f1_threshold(y_test, probabilities["lightgbm"])
    return out


def main(team: str, fork: str) -> None:
    raw = pd.concat(read_raw(ROOT / load_config()["data"]["raw_file"]), ignore_index=True)
    full = their_features(raw)
    cut = their_features(raw.iloc[:ROWS_IN_THEIR_FILE])
    tenth = cut.iloc[9::10]  # every 10th row, as `skiprows=i % 10 != 0` keeps them

    team_model = lgb.Booster(model_file=str(Path(team) / "credit_risk_model.lgb"))
    fork_model = lgb.Booster(model_file=str(Path(fork) / "credit_risk_model.lgb"))
    columns = team_model.feature_name()
    assert columns == fork_model.feature_name() and sorted(columns) == sorted(load_features())
    _, team_X, _, team_y = split(cut, columns)
    _, fork_X, _, fork_y = split(tenth, columns)
    fork_probability = fork_model.predict(fork_X)

    by_grade = cut.groupby("grade")["default"].mean()
    record(
        "reference_check",
        {
            "raw_rows": len(raw),
            "full_file_resolved": len(full),
            "full_file_default_rate": float(full["default"].mean()),
            "their_file_rows": ROWS_IN_THEIR_FILE,
            "their_file_resolved": len(cut),
            "their_file_default_rate": float(cut["default"].mean()),
            "full_file_resolved_issued_before_2014": int((full["issue_year"] < 2014).sum()),
            "their_file_resolved_issued_before_2014": int((cut["issue_year"] < 2014).sum()),
            "tenth_sample_rows": len(tenth),
            "team_model_training_rows": training_rows(team_model),
            "fork_model_training_rows": training_rows(fork_model),
            "team_test_best_f1_threshold": best_f1_threshold(team_y, team_model.predict(team_X)),
            "full_grade_a_default_rate": float(full.loc[full["grade"] == 1, "default"].mean()),
            "full_grade_g_default_rate": float(full.loc[full["grade"] == 7, "default"].mean()),
            "team_split_train_rows": len(cut) - len(team_y),
            "team_split_test_rows": len(team_y),
            "team_model_rescored": scores(team_y, team_model.predict(team_X), 0.55),
            "fork_model_rescored_at_0_45": scores(fork_y, fork_probability, 0.45),
            "fork_models_retrained": retrain(tenth, columns),
            "grade_a_default_rate": float(by_grade.loc[1]),
            "grade_g_default_rate": float(by_grade.loc[7]),
            "tenth_grade_a_default_rate": float(tenth.loc[tenth["grade"] == 1, "default"].mean()),
            "tenth_grade_g_default_rate": float(tenth.loc[tenth["grade"] == 7, "default"].mean()),
            "corr_int_rate_grade": float(cut["int_rate"].corr(cut["grade"])),
            "corr_loan_amnt_installment": float(cut["loan_amnt"].corr(cut["installment"])),
            "corr_fico_low_default": float(cut["fico_range_low"].corr(cut["default"])),
        },
    )


if __name__ == "__main__":
    main(*sys.argv[1:3])
