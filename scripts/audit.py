"""M1 label-maturity audit: record the numbers in results.json and draw the figures."""

import pandas as pd

from creditreplay.audit import plot_all, run_audit
from creditreplay.config import ROOT, load_config, load_features
from creditreplay.results import record


def main() -> None:
    config = load_config()
    loans = pd.read_parquet(ROOT / config["data"]["processed_dir"] / "loans36.parquet")
    snapshot = config["data"]["snapshot_month"]
    lag = config["labels"]["chargeoff_lag_months"]
    splits = config["splits"]
    sections, tables = run_audit(loans, load_features(), snapshot, lag, splits)
    for name, values in sections.items():
        record(name, values)
    plot_all(tables, splits["train"][0], snapshot, lag, ROOT / "reports" / "figures")
    print(f"Audit sections written: {', '.join(sections)}")


if __name__ == "__main__":
    main()
