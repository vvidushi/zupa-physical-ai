.PHONY: install test lint smoke warehouse-build warehouse-analyse

install:
	pip install -e ".[dev,warehouse]"

test:
	python tests/main.py

lint:
	ruff check scripts tests

# Gate 1: a random agent runs end-to-end and produces a valid TrialRecord.
smoke:
	python scripts/main.py smoke

warehouse-build:
	python scripts/main.py warehouse build

warehouse-analyse:
	python scripts/main.py warehouse analyse
