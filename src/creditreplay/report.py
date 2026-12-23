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
    cutoffs = results["m4_calibration"]["cutoffs_on_test"]
    return _table(
        ["Question", "Baseline", "Result", "Difference (95% interval)"],
        [
            [
                "Does a random split flatter the model? (AUC, same loans)",
                f"random split {split['random_split_auc']:.4f}",
                f"out-of-time {split['out_of_time_auc']:.4f}",
                f"random minus out-of-time {_signed(split['difference'])}",
            ],
            [
                "Does the model add lift over `sub_grade`? (AUC, out-of-time)",
                f"`sub_grade` {champion['models']['sub_grade']['auc']['value']:.4f}",
                f"model {champion['models']['with_lendingclub']['auc']['value']:.4f}",
                _signed(champion["auc_differences"]["with_lendingclub_minus_sub_grade"]),
            ],
            [
                "Does the money-based cutoff pay? (net return per dollar)",
                f"approve everyone {_pct(cutoffs['approve_all']['net_return'])}",
                f"cutoff {_pct(cutoffs['profit']['net_return'])}, "
                f"approving {_pct(cutoffs['profit']['approval_rate'])}",
                f"{_points(results['m4_calibration']['return_minus_approve_all'])}",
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


RENDERERS = {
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
