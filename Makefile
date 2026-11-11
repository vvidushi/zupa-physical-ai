.PHONY: install test lint smoke pipeline

install:
	pip install -e ".[dev]"

test:
	pytest -q

lint:
	ruff check zupa tests

# Gate 1: a random agent runs end-to-end and produces a valid TrialRecord.
smoke:
	python scripts/smoke_test.py

# Data pipeline: sources -> validated, transformed episodes -> DuckDB warehouse + monitoring report.
pipeline:
	python -m zupa.pipeline
