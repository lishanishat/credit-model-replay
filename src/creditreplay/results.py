"""reports/results.json is the single source of every published number."""

import json
from pathlib import Path

from creditreplay.config import ROOT

RESULTS_PATH = ROOT / "reports" / "results.json"


def read_results(path: Path = RESULTS_PATH) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def record(section: str, values: dict, path: Path = RESULTS_PATH) -> None:
    """Replace one section, leaving the others alone. NaN is refused."""
    results = read_results(path)
    results[section] = values
    text = json.dumps(results, indent=2, sort_keys=True, allow_nan=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(text + "\n")
    temporary.replace(path)
