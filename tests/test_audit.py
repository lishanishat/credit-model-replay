"""The audit on eight invented loans, small enough to check by hand.

Snapshot 2019-03, charge-off lag 5 months.

  loan  issued   last paid  outcome     months on book
  A     2015-01  2015-04    default     3
  B     2015-01  never      default     0
  C     2015-01  2018-01    paid        36
  D     2015-02  2016-02    default     12
  E     2018-01  2019-03    unresolved
  F     2018-01  2018-03    default     2
  G     2018-01  2018-07    paid        6
  H     2018-01  2019-03    unresolved
"""

import pandas as pd
import pytest

from creditreplay.audit import connect, plot_all, query, run_audit

SPLITS = {"train": ["2015-02", "2015-02"], "test": ["2018-01", "2018-01"]}


@pytest.fixture
def loans() -> pd.DataFrame:
    issued = ["2015-01"] * 3 + ["2015-02"] + ["2018-01"] * 4
    paid = ["2015-04", None, "2018-01", "2016-02", "2019-03", "2018-03", "2018-07", "2019-03"]
    return pd.DataFrame(
        {
            "issue_d": pd.to_datetime(issued, format="%Y-%m"),
            "last_pymnt_d": pd.to_datetime(paid, format="%Y-%m"),
            "default": pd.array([1, 1, 0, 1, pd.NA, 1, 0, pd.NA], dtype="Int8"),
            # not collected in 2015-01, complete afterwards
            "new_field": [None, None, None, 1.0, 1.0, 1.0, 1.0, 1.0],
            "complete": [1.0] * 8,
        }
    )


@pytest.fixture
def audit(loans):
    return run_audit(loans, ["new_field", "complete"], "2019-03", 5, SPLITS)


def test_missingness_before_and_after_training_starts(audit):
    result = audit[0]["audit_missingness"]
    assert result["never_missing"] == ["complete"]
    field = result["features"]["new_field"]
    assert field["monthly_before_train_start"] == {"min": 1.0, "max": 1.0}
    assert field["monthly_from_train_start"] == {"min": 0.0, "max": 0.0}
    assert field["low_in_every_month_since"] == "2015-02"
    assert field["last_month_mostly_missing"] == "2015-01"
    assert field["share_missing_by_issue_year"] == {"2015": 0.75, "2018": 0.0}
    assert result["features_over_structural_threshold_before_train_start"] == ["new_field"]
    assert result["features_over_structural_threshold_from_train_start"] == []


def test_vintage_counts_defaults_over_the_whole_cohort(audit):
    cohort = audit[0]["audit_vintage"]["cohorts"]["2015"]
    # B defaults at month 0, A at month 3, D at month 12; four loans in the cohort
    assert cohort["n_loans"] == 4
    assert cohort["curve"][:4] == [0.25, 0.25, 0.25, 0.5]
    assert cohort["curve"][12] == 0.75


def test_vintage_stops_where_the_youngest_loan_could_still_be_seen(audit):
    cohorts = audit[0]["audit_vintage"]["cohorts"]
    # 2018-01 to 2019-03 is 14 months, minus the 5-month lag
    assert cohorts["2018"]["last_month_plotted"] == 9
    assert cohorts["2018"]["rate_at_last_month_plotted"] == 0.25


def test_cohort_too_young_to_observe_is_not_drawn(loans):
    sections, _ = run_audit(loans, ["complete"], "2018-03", 5, SPLITS)
    assert list(sections["audit_vintage"]["cohorts"]) == ["2015"]


def test_resolution_and_default_rates(audit):
    resolution = audit[0]["audit_resolution"]
    rates = audit[0]["audit_default_rate"]["by_issue_month"]
    assert resolution["last_known_issue_month"] == "2015-02"
    assert resolution["by_issue_month"]["2018-01"]["share_resolved"] == 0.5
    assert rates["2015-01"]["eventual"] == pytest.approx(2 / 3, abs=1e-6)
    assert rates["2018-01"] == {
        "resolved_only": 0.5,  # F out of F and G
        "eventual": None,
        "lower_bound": 0.25,  # F out of four
        "upper_bound": 0.75,  # F, E and H out of four
    }


def test_windows_and_payment_timing(audit):
    result = audit[0]["audit_default_rate"]
    assert result["windows"]["test"]["n_unresolved"] == 2
    assert result["windows"]["train"]["resolved_default_rate"] == 1.0
    # known cohorts: defaults finish at months 3, 0 and 12; the one payoff at month 36
    timing = result["last_payment_by_month_on_book_known_cohorts"]
    assert timing["6"]["share_of_defaults"] == pytest.approx(2 / 3, abs=1e-6)
    assert timing["12"] == {"share_of_defaults": 1.0, "share_of_payoffs": 0.0}
    assert timing["36"]["share_of_payoffs"] == 1.0


def test_a_later_resolved_month_is_not_known_after_an_unresolved_one(loans):
    extra = loans.iloc[[2]].assign(issue_d=pd.Timestamp("2018-02-01"))
    con = connect(pd.concat([loans, extra], ignore_index=True), ["complete"])
    monthly = query(con, "resolution", min_resolved=0.99)
    assert monthly["share_resolved"].iloc[-1] == 1.0
    assert not monthly["is_known"].iloc[-1]


def test_figures_are_written(audit, tmp_path):
    plot_all(audit[1], "2015-02", "2019-03", 5, tmp_path)
    assert len(list(tmp_path.glob("audit_*.png"))) == 4
