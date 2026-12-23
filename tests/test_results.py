"""Published numbers come from results.json and nowhere else."""

import pytest

from creditreplay.config import ROOT
from creditreplay.report import render
from creditreplay.results import read_results, record

README = "before\n<!-- results:raw_file:start -->\nstale\n<!-- results:raw_file:end -->\nafter\n"


def test_record_replaces_one_section_only(tmp_path):
    path = tmp_path / "results.json"
    record("a", {"x": 1}, path)
    record("b", {"y": 2}, path)
    record("a", {"x": 3}, path)
    assert read_results(path) == {"a": {"x": 3}, "b": {"y": 2}}


def test_record_refuses_nan(tmp_path):
    with pytest.raises(ValueError):
        record("a", {"auc": float("nan")}, tmp_path / "results.json")


def test_render_fills_the_block_and_is_repeatable():
    results = {"raw_file": {"name": "f.gz", "bytes": 1234, "sha256": "ab" * 32}}
    once = render(README, results)
    assert "1,234" in once and "stale" not in once
    assert once.startswith("before\n") and once.endswith("after\n")
    assert render(once, results) == once


def test_render_fails_loudly_without_results():
    with pytest.raises(KeyError):
        render(README, {})


def test_committed_readme_matches_committed_results():
    readme = (ROOT / "README.md").read_text()
    assert render(readme, read_results()) == readme
