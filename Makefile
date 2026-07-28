.PHONY: install dev test lint train score

install:
	pip install -e .

dev:
	pip install -e ".[dev,lightgbm]"

test:
	pytest -q

# Train on the latest available snapshot and promote it.
train:
	python -m churn_pipeline.cli train --as-of $(AS_OF)

# Score a snapshot with the current production model.
score:
	python -m churn_pipeline.cli score --as-of $(AS_OF)
