"""python scripts/evaluate.py [select|test]. With no argument, both, in that order."""

import sys
import time

import pandas as pd

from creditreplay import evaluation
from creditreplay.config import ROOT, load_config
from creditreplay.results import read_results, record


def main(stage: str = "all") -> None:
    config = load_config()
    loans = pd.read_parquet(ROOT / config["data"]["processed_dir"] / "loans36.parquet")
    started = time.time()
    if stage in ("all", "select"):
        record("selection", evaluation.select(loans, config))
        print(f"select done after {time.time() - started:.0f}s")
    if stage in ("all", "test"):
        selection = read_results().get("selection")
        if selection is None:
            sys.exit("Run the select stage first.")
        for name, values in evaluation.test(loans, config, selection).items():
            record(name, values)
        print(f"test done after {time.time() - started:.0f}s")


if __name__ == "__main__":
    main(*sys.argv[1:2])
