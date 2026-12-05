.PHONY: install test lint format selftest gui gui-sim stream-demo bench-streaming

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

# --- Streaming (M2) ---------------------------------------------------------------
# The desktop app with the recommended local models (environment: .venvs/bench).
gui:
	HF_HUB_CACHE=$(CURDIR)/.model-cache/huggingface .venvs/bench/bin/s2st gui

# The desktop app with fake models: no downloads, works in any environment with PySide6.
gui-sim:
	s2st gui --simulation

# Streaming CLI on a real-time replay of a test file, real models.
stream-demo:
	HF_HUB_CACHE=$(CURDIR)/.model-cache/huggingface .venvs/bench/bin/s2st stream \
		--config configs/recommended/en-fr.yaml --input data/test_audio/en/1512.wav --output out_stream.wav

bench-streaming:
	python -m benchmarks.streaming_bench fake
