.PHONY: install test lint smoke eval pipeline azure-login azure-push azure-pull azure-ls

install:
	pip install -e ".[dev]"

test:
	pytest -q

lint:
	ruff check zupa tests

# Gate 1: a random agent runs end-to-end and produces a valid TrialRecord.
smoke:
	python scripts/smoke_test.py

# Evaluation (298-79): rebuild the side-by-side table from every model's results.
# Run one model: python -m zupa.eval.run --policy <module:factory> --combine (see results/eval/README.md)
eval:
	python -m zupa.eval.run --combine

# Data pipeline: sources -> validated, transformed episodes -> DuckDB warehouse + monitoring report.
pipeline:
	python -m zupa.pipeline

# Shared Azure Blob Storage for gitignored artifacts (docs/azure_storage.md).
# PATHS="data/warehouse" narrows a push/pull; the default skips data/raw.
azure-login:
	scripts/azure_storage.sh login

azure-push:
	scripts/azure_storage.sh push $(PATHS)

azure-pull:
	scripts/azure_storage.sh pull $(PATHS)

azure-ls:
	scripts/azure_storage.sh ls $(PREFIX)
