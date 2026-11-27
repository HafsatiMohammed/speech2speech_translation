#!/usr/bin/env bash
# Run the slow contract tests for each ASR, translator and TTS backend against real weights.
# One virtual environment per install extra, because the extras do not all coexist.
# All weights are downloaded inside the repo, so they are easy to find and remove.
#
#   scripts/test_backends.sh                 # every backend for this platform
#   scripts/test_backends.sh nemo qwen-asr   # only these extras
#   scripts/test_backends.sh mlx-stt -k "mlx-moulsot or mlx-fihria"   # only these tests
#   scripts/test_backends.sh --where         # show where everything is and how big
#   scripts/test_backends.sh --rm ORG/NAME   # delete one Hugging Face model
#   scripts/test_backends.sh --clean         # delete the downloaded weights
#   scripts/test_backends.sh --clean-all     # delete weights, environments and logs
#
#   PYTHON=python3.11 scripts/test_backends.sh lightning-whisper-mlx
#       use another interpreter for the environments (lightning-whisper-mlx
#       does not install on Python 3.12 or later)
set -u
cd "$(dirname "$0")/.."
ROOT="$(pwd)"
PYTHON="${PYTHON:-python3}"

CACHE="$ROOT/.model-cache"
export HF_HUB_CACHE="$CACHE/huggingface"        # Hugging Face weights (most backends)
export HUGGINGFACE_HUB_CACHE="$HF_HUB_CACHE"    # same, older variable name
export MODELSCOPE_CACHE="$CACHE/modelscope"     # Paraformer (FunASR downloads from ModelScope)
export TORCH_HOME="$CACHE/torch"
export NEMO_CACHE_DIR="$CACHE/nemo"
MLX_MODELS="$ROOT/mlx_models"                   # lightning-whisper-mlx, fixed by the library
VENVS="$ROOT/.venvs"
RESULTS="$ROOT/results"

# Packages an extra needs that pip cannot get from the extra itself: not on PyPI,
# or they must be installed without their declared dependencies.
no_deps_for() {
  case "$1" in
    irodori-tts)
      echo "irodori-tts @ git+https://github.com/Aratako/Irodori-TTS@382205679ebc32295b7d1bfb329327d04c8f4eed"
      echo "dacvae @ git+https://github.com/facebookresearch/dacvae@414c20785fc3a28373073ea8ef7a1316eeeaca6e"
      echo "descript-audiotools==0.7.2"
      ;;
  esac
}

# A local server some HTTP backends are tested against. openai-speech: mlx-audio's
# OpenAI-compatible server (Apple Silicon), in its own environment, on port 8765.
SERVER_PID=""
start_server_for() {
  case "$1" in
    openai-speech)
      local srv="$VENVS/mlx-audio-server"
      [ -d "$srv" ] || "$PYTHON" -m venv "$srv"
      "$srv/bin/pip" install -q "mlx-audio[server]==0.6.8" >> "$RESULTS/install-$1.log" 2>&1 || return 1
      mkdir -p "$RESULTS/mlx-audio-server"
      "$srv/bin/mlx_audio.server" --host 127.0.0.1 --port 8765 --log-dir "$RESULTS/mlx-audio-server" \
        > "$RESULTS/server-$1.log" 2>&1 &
      SERVER_PID=$!
      for _ in $(seq 1 120); do
        curl -sf -o /dev/null http://127.0.0.1:8765/docs && return 0
        sleep 1
      done
      echo "server for $1 did not start, see $RESULTS/server-$1.log" >&2
      return 1
      ;;
  esac
}
stop_server() { [ -n "$SERVER_PID" ] && kill "$SERVER_PID" 2>/dev/null; SERVER_PID=""; }
trap stop_server EXIT

size_of() { [ -e "$1" ] && du -sh "$1" 2>/dev/null | cut -f1 || echo "-"; }

where() {
  echo "weights:"
  for dir in "$HF_HUB_CACHE" "$MODELSCOPE_CACHE" "$TORCH_HOME" "$NEMO_CACHE_DIR" "$MLX_MODELS"; do
    printf "  %6s  %s\n" "$(size_of "$dir")" "$dir"
  done
  if [ -d "$HF_HUB_CACHE" ]; then
    # The files of a model are links into a store shared by the whole cache
    # ($HF_HUB_CACHE/blobs), so follow the links to get the real size.
    for dir in "$HF_HUB_CACHE"/models--*; do
      [ -d "$dir/snapshots" ] || continue
      name="$(basename "$dir" | sed -e 's/^models--//' -e 's|--|/|')"
      printf "          %6s  %s\n" "$(du -shL "$dir/snapshots" 2>/dev/null | cut -f1)" "$name"
    done
  fi
  echo "environments:"
  printf "  %6s  %s\n" "$(size_of "$VENVS")" "$VENVS"
  echo "logs:"
  printf "  %6s  %s\n" "$(size_of "$RESULTS")" "$RESULTS"
}

clean() {
  where
  printf "\nDelete: %s\nProceed? [y/N] " "$*"
  read -r answer
  case "$answer" in
    y|Y) for dir in "$@"; do rm -rf -- "$dir"; done; echo "deleted." ;;
    *)   echo "nothing deleted." ;;
  esac
}

remove_models() {
  # Deleting a models--* folder by hand would leave its files behind in the
  # shared store, so this goes through the Hugging Face tool.
  hf="$(ls "$VENVS"/*/bin/hf 2>/dev/null | head -1)"
  [ -n "$hf" ] || { echo "no environment with the hf tool yet; run a backend first" >&2; exit 2; }
  for repo in "$@"; do
    "$hf" cache rm "model/$repo" --cache-dir "$HF_HUB_CACHE"
  done
}

tests_for() {
  case "$1" in
    faster-whisper)        echo "faster-whisper" ;;
    nano-parakeet)         echo "parakeet-tdt" ;;
    nemo)                  echo "parakeet-unified or nemotron-en or orukeet or nemotron-farsi" ;;
    paraformer)            echo "paraformer" ;;
    qwen3-asr)             echo "qwen3-asr-hf" ;;
    qwen-asr)              echo "qwen-moulsot or qwen-fihria" ;;
    mlx-stt)               echo "mlx-whisper or mlx-parakeet or mlx-moulsot or mlx-fihria" ;;
    lightning-whisper-mlx) echo "lightning-whisper-mlx" ;;
    kokoro)                echo "kokoro" ;;
    kittentts)             echo "kittentts" ;;
    pocket-tts)            echo "pocket-tts" ;;
    mms-tts)               echo "mms-tts" ;;
    mlx-tts)               echo "mlx-qwen3-tts" ;;
    phonon)                echo "phonon" ;;
    chattts)               echo "chattts" ;;
    omnivoice)             echo "omnivoice" ;;
    irodori-tts)           echo "irodori-tts" ;;
    habibi)                echo "habibi" ;;
    nllb)                  echo "TestTranslatorContract and (nllb or pivot-nllb)" ;;
    marian)                echo "TestTranslatorContract and terjman" ;;
    prompted-lm)           echo "TestTranslatorContract and (hy-mt3 or atlas-chat)" ;;
    translategemma)        echo "TestTranslatorContract and translategemma" ;;
    openai-speech)         echo "openai-speech" ;;
    drama3|minimax)        echo "$1 and not $1" ;;   # no case: needs a server / key (see docs)
    *) echo "unknown extra: $1" >&2; return 1 ;;
  esac
}

case "${1:-}" in
  --where)     where; exit 0 ;;
  --rm)        shift; remove_models "$@"; exit 0 ;;
  --clean)     clean "$CACHE" "$MLX_MODELS"; exit 0 ;;
  --clean-all) clean "$CACHE" "$MLX_MODELS" "$VENVS" "$RESULTS"; exit 0 ;;
  --*)         echo "unknown option: $1" >&2; exit 2 ;;
esac

only=""
extras=""
while [ "$#" -gt 0 ]; do
  case "$1" in
    -k) only="$2"; shift 2 ;;
    *)  extras="$extras $1"; shift ;;
  esac
done

if [ -n "$extras" ]; then
  :
elif [ "$(uname)" = "Darwin" ]; then
  extras="faster-whisper mlx-stt"
else
  extras="faster-whisper nano-parakeet nemo paraformer qwen3-asr qwen-asr"
fi

mkdir -p "$RESULTS" "$CACHE"
summary=""
for extra in $extras; do
  expr="$(tests_for "$extra")" || exit 2
  [ -n "$only" ] && expr="$only"
  env="$VENVS/$extra"
  echo "=== $extra"
  [ -d "$env" ] || "$PYTHON" -m venv "$env"
  pkgs=()
  while IFS= read -r line; do [ -n "$line" ] && pkgs+=("$line"); done < <(no_deps_for "$extra")
  if ! { "$env/bin/pip" install -q -e ".[dev,$extra]" &&
         { [ "${#pkgs[@]}" -eq 0 ] || "$env/bin/pip" install -q --no-deps "${pkgs[@]}"; }; } \
       > "$RESULTS/install-$extra.log" 2>&1; then
    echo "install failed, last lines of $RESULTS/install-$extra.log:"
    tail -5 "$RESULTS/install-$extra.log"
    summary="$summary\n$extra: INSTALL FAILED"
    continue
  fi
  if ! start_server_for "$extra"; then
    summary="$summary\n$extra: SERVER FAILED"
    stop_server
    continue
  fi
  "$env/bin/pytest" -m slow -k "$expr" -rs --tb=short 2>&1 | tee "$RESULTS/contract-$extra.log"
  stop_server
  summary="$summary\n$extra: $(tail -1 "$RESULTS/contract-$extra.log")"
done

printf "\n=== summary%b\n\n" "$summary"
where
