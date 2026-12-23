"""Build data/processed/loans36.parquet and record the row reconciliation."""

from creditreplay.clean import clean, payment_identity_gap, read_raw
from creditreplay.config import ROOT, load_config
from creditreplay.results import record


def main() -> None:
    config = load_config()
    loans, counts = clean(
        read_raw(ROOT / config["data"]["raw_file"]), config["data"]["term_months"]
    )
    target = ROOT / config["data"]["processed_dir"] / "loans36.parquet"
    target.parent.mkdir(parents=True, exist_ok=True)
    loans.to_parquet(target, index=False)
    counts["max_payment_identity_gap_usd"] = round(payment_identity_gap(loans), 4)
    counts["last_payment_month_max"] = loans["last_pymnt_d"].max().strftime("%Y-%m")
    record("row_counts", counts)
    print(counts)


if __name__ == "__main__":
    main()
