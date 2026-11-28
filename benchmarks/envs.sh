#!/usr/bin/env bash
# Build the two environments the M1 benchmark needs. Each configuration (ASR + MT + TTS)
# must run in one process, so every backend it uses must install into one environment.
#
#   benchmarks/envs.sh            # build both (idempotent: reinstalls the package only)
#
# bench         torch 2.15, mlx-audio 0.6.8: every verified backend except Habibi
# bench-habibi  torch 2.8,  mlx-audio 0.6.5: Habibi (pins torch<2.9) + every ASR and MT
#               backend; pip cannot resolve mlx-audio 0.6.8 next to Habibi's f5-tts
# bench-comet   unbabel-comet only (scoring, own process): it pins transformers<5,
#               numpy<2 and huggingface_hub<1, which no backend environment accepts
set -eu
cd "$(dirname "$0")/.."
PYTHON="${PYTHON:-python3.12}"

MAIN="mlx-stt,faster-whisper,nllb,marian,prompted-lm,translategemma,kokoro,kittentts,pocket-tts,mms-tts,mlx-tts,phonon,chattts,omnivoice,irodori-tts,mt-eval,bench,dev"
HABIBI="habibi,mlx-stt,faster-whisper,nllb,marian,prompted-lm,translategemma,mt-eval,bench,dev"
# Irodori-TTS is not on PyPI; same pins as src/test_asr_backends.sh (no_deps_for).
IRODORI_NO_DEPS=(
  "irodori-tts @ git+https://github.com/Aratako/Irodori-TTS@382205679ebc32295b7d1bfb329327d04c8f4eed"
  "dacvae @ git+https://github.com/facebookresearch/dacvae@414c20785fc3a28373073ea8ef7a1316eeeaca6e"
  "descript-audiotools==0.7.2"
)

build() {
  local env=".venvs/$1" extras="$2"
  [ -d "$env" ] || "$PYTHON" -m venv "$env"
  "$env/bin/pip" install -q --upgrade pip
  "$env/bin/pip" install -q -e ".[$extras]"
}

mkdir -p results/bench
build bench "$MAIN" > results/bench/install-bench.log 2>&1
.venvs/bench/bin/pip install -q --no-deps "${IRODORI_NO_DEPS[@]}" >> results/bench/install-bench.log 2>&1
# Kokoro ja/zh and KittenTTS ja need misaki's G2P extras; ja also needs the UniDic
# dictionary for MeCab (774 MB, downloaded into the venv).
.venvs/bench/bin/pip install -q "misaki[ja,zh]" >> results/bench/install-bench.log 2>&1
[ -d .venvs/bench/lib/python3.12/site-packages/unidic/dicdir ] || .venvs/bench/bin/python -m unidic download >> results/bench/install-bench.log 2>&1
build bench-habibi "$HABIBI" > results/bench/install-bench-habibi.log 2>&1
[ -d .venvs/bench-comet ] || "$PYTHON" -m venv .venvs/bench-comet
.venvs/bench-comet/bin/pip install -q "unbabel-comet==2.2.7" psutil "setuptools<81" > results/bench/install-bench-comet.log 2>&1
for env in bench bench-habibi bench-comet; do
  .venvs/$env/bin/pip freeze --exclude-editable > "results/bench/freeze-$env.txt"
done
echo "built .venvs/bench, .venvs/bench-habibi and .venvs/bench-comet; package lists in results/bench/freeze-*.txt"
