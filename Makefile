.PHONY: install test lint smoke

install:
	pip install -e ".[dev]"

test:
	pytest -q

lint:
	ruff check zupa tests

# Gate 1: a random agent runs end-to-end and produces a valid TrialRecord.
smoke:
	python scripts/smoke_test.py
