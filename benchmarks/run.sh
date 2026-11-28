#!/usr/bin/env bash
# The full M1 benchmark (Phases 1-3), resumable: rerun it after any stop and it skips every
# item already in results/bench/*.jsonl. caffeinate -dimsu keeps the Mac awake throughout.
#   benchmarks/run.sh            # progress in results/bench/run.log
#   .venvs/bench/bin/python benchmarks/report.py   # then: docs/benchmark-m1.md + figures
set -eu
cd "$(dirname "$0")/.."
mkdir -p results/bench
exec caffeinate -dimsu .venvs/bench/bin/python -u benchmarks/bench.py all >> results/bench/run.log 2>&1
