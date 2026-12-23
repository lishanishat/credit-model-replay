# Find the package even if the editable-install file is skipped (macOS can mark it hidden).
export PYTHONPATH := src

.PHONY: setup data audit evaluate backtest report test lint all

setup:      ## Install the exact locked environment
	uv sync --locked

data:       ## Get the raw file and verify its checksum
	uv run --group data python scripts/get_data.py

audit:      ## M1: clean data and audit label maturity
	uv run python scripts/clean.py
	uv run python scripts/audit.py

evaluate:   ## M2-M4: splits, champion vs. challenger, calibration
	uv run python scripts/evaluate.py

backtest:   ## M5-M6 (v2): drift and retraining policies
	uv run python scripts/backtest.py

report:     ## Fill README tables from reports/results.json
	uv run python scripts/report.py

lint:
	uv run ruff check .
	uv run ruff format --check .

test: lint  ## Lint and run the tests
	uv run pytest

all: setup data audit evaluate report test   ## backtest joins in v2

check-references:  ## Test the claims in the team repo and old fork (needs both cloned alongside)
	uv run python scripts/check_references.py ../flit-reference ../credit-risk-assistant
