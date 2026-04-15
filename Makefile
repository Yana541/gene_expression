.PHONY: train train-sklearn check clean

PYTHON ?= python3

train:
	$(PYTHON) src/train_and_analyze.py --model catboost

train-sklearn:
	$(PYTHON) src/train_and_analyze.py --model sklearn

check:
	$(PYTHON) -m py_compile src/train_and_analyze.py

clean:
	rm -rf src/__pycache__ .pytest_cache .mypy_cache .ruff_cache
