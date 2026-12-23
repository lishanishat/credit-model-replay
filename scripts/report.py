"""Rewrite the README's generated tables from reports/results.json."""

from creditreplay.config import ROOT
from creditreplay.report import render
from creditreplay.results import read_results

readme = ROOT / "README.md"
readme.write_text(render(readme.read_text(), read_results()))
print("README tables updated from reports/results.json")
