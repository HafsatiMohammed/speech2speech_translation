.PHONY: install test lint format selftest

install:
	pip install -e ".[dev]"

test:
	pytest

lint:
	ruff check .
	ruff format --check .

format:
	ruff check --fix .
	ruff format .

selftest:
	s2st selftest --config configs/fake.yaml
