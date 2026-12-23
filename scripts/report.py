"""Rewrite the README's generated tables from reports/results.json."""

from creditreplay.config import ROOT
from creditreplay.plots import plot_all
from creditreplay.report import render
from creditreplay.results import read_results

results = read_results()
if "m3_champion" in results:
    plot_all(results, ROOT / "reports" / "figures")
readme = ROOT / "README.md"
readme.write_text(render(readme.read_text(), results))
print("README tables and figures updated from reports/results.json")
