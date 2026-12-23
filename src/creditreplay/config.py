"""Load the YAML configuration."""

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def _read(name: str) -> dict:
    return yaml.safe_load((ROOT / "configs" / name).read_text())


def load_config() -> dict:
    return _read("base.yaml")


def load_features(include_lendingclub: bool = True) -> list[str]:
    """Approved model features, with or without LendingClub's own risk outputs."""
    groups = _read("features.yaml")
    lendingclub = groups["lendingclub_outputs"] if include_lendingclub else []
    return [*lendingclub, *groups["borrower"]]
