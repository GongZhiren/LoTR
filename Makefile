.PHONY: install test verify

install:
	python -m pip install -e '.[dev]'

verify:
	python scripts/verify_artifacts.py

test: verify
	pytest
