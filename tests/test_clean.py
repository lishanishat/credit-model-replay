import pandas as pd

from creditreplay.clean import EVALUATION, clean, payment_identity_gap
from creditreplay.config import load_features


def raw(**columns):
    n = len(columns["loan_status"])
    base = {c: [1.0] * n for c in [*load_features(), *EVALUATION]}
    base |= {
        "grade": ["B"] * n,
        "sub_grade": ["B3"] * n,
        "emp_length": ["10+ years"] * n,
        "int_rate": [" 13.56%"] * n,
        "revol_util": ["50%"] * n,
        "issue_d": ["Dec-2015"] * n,
        "last_pymnt_d": ["Jan-2018"] * n,
        "term": [" 36 months"] * n,
    }
    frame = pd.DataFrame(base | columns)
    text = frame.select_dtypes(exclude="number").columns
    return frame.astype({c: "string" for c in text})


def test_counts_reconcile_and_values_convert():
    chunk = raw(
        loan_status=[
            "Fully Paid",
            "Charged Off",
            "Current",
            "Does not meet the credit policy. Status:Fully Paid",
            "Default",
            "Fully Paid",
        ],
        term=[" 36 months"] * 5 + [" 60 months"],
    )
    loans, counts = clean([chunk])
    assert counts["raw_rows"] == 6
    assert counts["term_rows"] == counts["policy_exceptions"] + counts["final_rows"] == 5
    assert counts["resolved"] + counts["unresolved"] == counts["final_rows"] == 4
    assert loans["default"].tolist() == [0, 1, pd.NA, 1]
    assert counts["defaults_without_last_pymnt_d"] == counts["paid_without_last_pymnt_d"] == 0
    assert loans.loc[0, ["grade", "sub_grade", "emp_length", "int_rate"]].tolist() == [
        2,
        8,
        10,
        13.56,
    ]
    assert loans.loc[0, "issue_d"] == pd.Timestamp("2015-12-01")


def test_payment_identity_gap():
    money = pd.DataFrame(
        {
            "total_pymnt": [110.0],
            "total_rec_prncp": [100.0],
            "total_rec_int": [9.0],
            "total_rec_late_fee": [0.0],
            "recoveries": [1.0],
        }
    )
    assert payment_identity_gap(money) == 0.0
