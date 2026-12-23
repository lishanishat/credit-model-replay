"""Fill the README's generated blocks from results.json.

A block sits between `<!-- results:NAME:start -->` and `<!-- results:NAME:end -->`.
"""

import re


def _raw_file(results: dict) -> str:
    raw = results["raw_file"]
    return (
        "| Raw file | Size (bytes) | SHA-256 |\n|---|---:|---|\n"
        f"| `{raw['name']}` | {raw['bytes']:,} | `{raw['sha256'][:16]}…` |"
    )


POLICY = {
    "approve_all": "Approve everyone",
    "sub_grade": "LendingClub `sub_grade`",
    "with_lendingclub": "Model with LendingClub features",
    "without_lendingclub": "Model without them",
}


def _table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(lines + ["| " + " | ".join(row) + " |" for row in rows])


def _interval(x: dict) -> str:
    return f"{x['value']:.4f} ({x['low']:.4f} to {x['high']:.4f})"


def _signed(x: dict) -> str:
    return f"{x['value']:+.4f} ({x['low']:+.4f} to {x['high']:+.4f})"


def _pct(value: float) -> str:
    return f"{value:.2%}"


def _points(x: dict) -> str:
    """A difference between two percentages, in percentage points."""
    return f"{100 * x['value']:+.2f} points ({100 * x['low']:+.2f} to {100 * x['high']:+.2f})"


def _headline(results: dict) -> str:
    split = results["m2_split"]["same_loans"]
    champion = results["m3_champion"]
    delay = results["label_delay"]
    hindsight, as_of = delay["matured_reference"], delay["by_lag_months"]["5"]
    return _table(
        ["Question (AUC on 2015 H2 loans)", "Baseline", "Result", "Difference (95% interval)"],
        [
            [
                "Does the model add lift over `sub_grade` within accepted loans?",
                f"`sub_grade` {champion['models']['sub_grade']['auc']['value']:.4f}",
                f"model {champion['models']['with_lendingclub']['auc']['value']:.4f}",
                _signed(champion["auc_differences"]["with_lendingclub_minus_sub_grade"]),
            ],
            [
                "How much does a random split flatter it? (same loans for both)",
                f"out-of-time {split['out_of_time_auc']:.4f}",
                f"random split {split['random_split_auc']:.4f}",
                _signed(split["difference"]),
            ],
            [
                f"What if it could only learn from outcomes known by {delay['as_of']}?",
                f"hindsight labels {hindsight['test_auc']:.4f}",
                f"known labels {as_of['test_auc']:.4f}",
                f"{as_of['test_auc'] - hindsight['test_auc']:+.4f} (no interval computed)",
            ],
        ],
    )


def _rows(results: dict) -> str:
    c = results["row_counts"]
    steps = [
        ("Rows in the raw file", c["raw_rows"]),
        ("36-month loans", c["term_rows"]),
        ("After removing credit-policy exceptions", c["final_rows"]),
        ("With a known outcome", c["resolved"]),
    ]
    return _table(["Step", "Loans"], [[name, f"{n:,}"] for name, n in steps])


def _splits(results: dict) -> str:
    split = results["m2_split"]
    a, b = split["random_split"], split["out_of_time_matured_labels"]
    rows = [["Loans", f"{a['n_loans']:,}", f"{b['n_loans']:,}"]]
    rows.append(["Default rate", _pct(a["default_rate"]), _pct(b["default_rate"])])
    labels = ("AUC", "Gini", "KS", "PR-AUC", "Log loss", "Brier")
    keys = ("auc", "gini", "ks", "pr_auc", "log_loss", "brier")
    rows += [
        [label, _interval(a[k]), _interval(b[k])] for label, k in zip(labels, keys, strict=True)
    ]
    return _table(["Metric", "Random split", "Out-of-time, matured labels (upper bound)"], rows)


def _models(results: dict) -> str:
    champion = results["m3_champion"]
    rows = [
        [POLICY[n], _interval(m["auc"]), f"{m['gini']:.4f}", f"{m['ks']:.4f}"]
        for n, m in champion["models"].items()
    ]
    names = {
        "with_lendingclub_minus_sub_grade": "With LendingClub features minus `sub_grade`",
        "without_lendingclub_minus_sub_grade": "Without them minus `sub_grade`",
        "with_lendingclub_minus_without_lendingclub": "With minus without",
    }
    diffs = [[names[k], _signed(v)] for k, v in champion["auc_differences"].items()]
    return (
        _table(["Score", "AUC (95% interval)", "Gini", "KS"], rows)
        + "\n\n"
        + _table(["Paired AUC difference", "Value (95% interval)"], diffs)
    )


def _approval(results: dict) -> str:
    rows = [
        [
            POLICY[r["policy"]],
            f"{r['share_of_loans']:.0%}",
            _pct(r["default_rate"]),
            _pct(r["net_return"]),
        ]  # fmt: skip
        for r in results["m3_champion"]["approval"]
    ]
    return _table(["Policy", "Approved", "Default rate", "Net return per dollar"], rows)


def _swaps(results: dict) -> str:
    groups = {
        "approved_by_both": "Approved by both",
        "swapped_in": "Only the model approves",
        "swapped_out": "Only `sub_grade` approves",
        "rejected_by_both": "Rejected by both",
    }
    rows = []
    for name, table in results["m3_champion"]["swap_sets"].items():
        rows += [
            [
                POLICY[name],
                groups[r["group"]],
                f"{r['n_loans']:,}",
                _pct(r["default_rate"]),
                _pct(r["net_return"]),
                f"${r['funded_amnt']:,.0f}",
            ]  # fmt: skip
            for r in table
        ]
    header = ["Challenger", "Group", "Loans", "Default rate", "Net return", "Funded"]
    return _table(header, rows)


def _calibration(results: dict) -> str:
    m4 = results["m4_calibration"]
    names = {
        "weighted_uncalibrated": "Class-weighted, uncalibrated",
        "unweighted_uncalibrated": "Unweighted, uncalibrated",
        "chosen": f"Chosen: {m4['method'].replace('_', ' + ')}",
    }
    rows = [
        [
            names[n],
            _pct(m4["mean_predicted"][n]),
            f"{s['brier']:.4f}",
            f"{s['log_loss']:.4f}",
            f"{s['ece']:.4f}",
        ]  # fmt: skip
        for n, s in m4["scores"].items()
    ]
    note = f"Actual default rate on the test window: {_pct(m4['actual_default_rate'])}."
    header = ["Probabilities", "Mean predicted", "Brier", "Log loss", "ECE"]
    return _table(header, rows) + "\n\n" + note


def _cutoffs(results: dict) -> str:
    names = {
        "approve_all": "Approve everyone",
        "max_return": "Best return per dollar",
        "f1": "Best F1",
    }
    rows = [
        [
            names[n],
            "none" if n == "approve_all" else f"{p['cutoff']:.3f}",
            _pct(p["approval_rate"]),
            _pct(p["default_rate"]),
            _pct(p["net_return"]),
        ]  # fmt: skip
        for n, p in results["m4_calibration"]["cutoffs_on_test"].items()
    ]
    header = ["Rule", "Cutoff", "Approved", "Default rate", "Net return per dollar"]
    return _table(header, rows)


def _label_delay(results: dict) -> str:
    delay = results["label_delay"]
    rows = [
        [
            f"{lag} months",
            f"{v['train_rows']:,}",
            _pct(v["share_of_issued_loans_usable"]),
            _pct(v["train_default_rate"]),
            f"{v['test_auc']:.4f}",
            f"{v['test_brier']:.4f}",
            _pct(v["test_mean_predicted"]),
        ]  # fmt: skip
        for lag, v in delay["by_lag_months"].items()
    ]
    v = delay["matured_reference"]
    rows.append(
        [
            "Matured labels (hindsight)",
            f"{v['train_rows']:,}",
            _pct(v["share_of_issued_loans_usable"]),
            _pct(v["train_default_rate"]),
            f"{v['test_auc']:.4f}",
            f"{v['test_brier']:.4f}",
            _pct(v["test_mean_predicted"]),
        ]  # fmt: skip
    )
    header = ["Charge-off lag", "Training loans", "Share of issued", "Training default rate",
              "Test AUC", "Test Brier", "Mean predicted"]  # fmt: skip
    note = (
        f"Model built as of {delay['as_of']}. Loans issued before then eventually defaulted at "
        f"{_pct(delay['eventual_default_rate_of_those'])}; the test window at "
        f"{_pct(delay['test_default_rate'])}."
    )
    return _table(header, rows) + "\n\n" + note


def _references(results: dict) -> str:
    r = results["reference_check"]
    team, fork = r["team_model_rescored"], r["fork_model_rescored_at_0_45"]
    again = r["fork_models_retrained"]
    lr, rf = again["logistic_regression"], again["random_forest"]
    lgbm = again["lightgbm_at_0_45"]

    def apr(s: dict) -> str:
        return f"AUC {s['auc']:.3f}, precision {s['precision']:.3f}, recall {s['recall']:.3f}"

    team_rows = [
        [
            '"Retrained on the full dataset"',
            f"Used a file cut off at {r['their_file_rows']:,} of {r['raw_rows']:,} rows: "
            f"{r['their_file_resolved']:,} of {r['full_file_resolved']:,} resolved loans, "
            f"{r['their_file_resolved_issued_before_2014']:,} of them issued before 2014",
            "No",
        ],
        [
            'Trained on "over 89,000" loans; "89,857 resolved loans"',
            f"The shipped model was trained on {r['team_model_training_rows']:,}. "
            f"{r['tenth_sample_rows']:,} is the size of an earlier 10% sample",
            "No",
        ],
        [
            "LightGBM: AUC 0.711, precision 0.34, recall 0.64, F1 0.45",
            f"The shipped model gives {apr(team)}, F1 {team['f1']:.3f}. The table is out of date",
            "No",
        ],
        [
            "Metadata file: AUC 0.7296, precision 0.3645, recall 0.5824, F1 0.4484",
            f"Rescoring the shipped model reproduces them: AUC {team['auc']:.4f}",
            "Yes",
        ],
        [
            'Website: "validated" decision threshold of 0.55',
            f"0.55 is the best-F1 cutoff on the test set itself "
            f"(sweep result: {r['team_test_best_f1_threshold']:.2f}), so it was not validated "
            "on separate data",
            "No",
        ],
        ["Logistic regression: AUC 0.715, precision 0.33, recall 0.67", apr(lr), "Yes"],
        ["Random forest: AUC 0.717, precision 0.35, recall 0.60", apr(rf), "Not reproduced"],
        [
            "Default rate from 5.4% (grade A) to 55.4% (grade G)",
            f"10% sample: {_pct(r['tenth_grade_a_default_rate'])} to "
            f"{_pct(r['tenth_grade_g_default_rate'])}. Their whole file: "
            f"{_pct(r['grade_a_default_rate'])} to {_pct(r['grade_g_default_rate'])}",
            "Grade G only",
        ],
        [
            "Correlations 0.96 (`int_rate`, `grade`), 0.95 (`loan_amnt`, `installment`), "
            "-0.13 (FICO, default)",
            f"{r['corr_int_rate_grade']:.2f}, {r['corr_loan_amnt_installment']:.2f}, "
            f"{r['corr_fico_low_default']:.2f}",
            "Yes",
        ],
        [
            "Notebooks named `01_data_cleaning` and `02_model_training`",
            "The files are `data_cleaning` and `model_evaluation`",
            "No",
        ],
        [
            "Saved notebook outputs",
            "The committed model outputs come from a run with a 479-row test set, so they show "
            "none of the table's numbers",
            "No",
        ],
    ]
    fork_rows = [
        ["2,260,701 loans", f"{r['raw_rows']:,} rows in the raw file", "Yes"],
        [
            "About 1.35M resolved loans, about 20% default",
            f"{r['full_file_resolved']:,} and {_pct(r['full_file_default_rate'])} from the raw "
            f"file. The committed notebook output shows {r['their_file_resolved']:,}",
            "Yes, but not by the committed notebook",
        ],
        [
            "Results trained on a 10% sample of about 135K loans",
            f"The 10% sample that reproduces the logistic regression row has "
            f"{r['tenth_sample_rows']:,} loans; the other rows do not reproduce exactly",
            "No",
        ],
        [
            "The app's LightGBM model: AUC 0.711",
            f"The saved model file was trained on {r['fork_model_training_rows']:,} loans and "
            f"scores AUC {fork['auc']:.3f} on the 10% sample's test split",
            "No",
        ],
        [
            "LightGBM at threshold 0.45: precision 0.34, recall 0.64, F1 0.45",
            f"Retrained: precision {lgbm['precision']:.3f}, recall {lgbm['recall']:.3f}, "
            f"F1 {lgbm['f1']:.3f}",
            "Not reproduced",
        ],
        [
            "Threshold 0.45 chosen as best F1",
            f"The sweep on the retrained model picks {again['lightgbm_best_f1_threshold']:.2f}",
            "Not reproduced",
        ],
        [
            "Explains each decision with SHAP",
            "`app.py` in the fork on GitHub has no SHAP or other explanation",
            "No",
        ],
        [
            "Adds full-dataset training, time-based validation and SHAP analysis",
            "None is in the fork; its own roadmap lists all three as not done",
            "No",
        ],
        ["About 37 leakage columns removed", "The notebook output says 37", "Yes"],
        [
            "The three models score within noise of each other",
            "No interval was computed",
            "Not shown",
        ],  # fmt: skip
    ]
    header = ["Claim", "What the code shows", "Supported?"]
    return (
        "**Team repo ([a-jaa/flit](https://github.com/a-jaa/flit))**\n\n"
        + _table(header, team_rows)
        + "\n\n**My earlier fork "
        "([lishanishat/credit-risk-assistant](https://github.com/lishanishat/credit-risk-assistant))"
        "**\n\n" + _table(header, fork_rows)
    )


RENDERERS = {
    "references": _references,
    "raw_file": _raw_file,
    "headline": _headline,
    "rows": _rows,
    "splits": _splits,
    "models": _models,
    "approval": _approval,
    "swaps": _swaps,
    "calibration": _calibration,
    "cutoffs": _cutoffs,
    "label_delay": _label_delay,
}

_BLOCK = re.compile(
    r"(<!-- results:(?P<name>\w+):start -->\n).*?(<!-- results:(?P=name):end -->)", re.DOTALL
)


def render(readme: str, results: dict) -> str:
    """Raises KeyError if a block has no renderer or its results do not exist yet."""
    return _BLOCK.sub(lambda m: f"{m[1]}{RENDERERS[m['name']](results)}\n{m[3]}", readme)
