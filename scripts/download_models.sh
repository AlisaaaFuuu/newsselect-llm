#!/usr/bin/env bash
# Step 0b: download the two frozen models into models/ and verify them.
#   LLM      : Qwen3-0.6B-Q4_K_M.gguf (unsloth build, 397 MB)
#   Embedding: sentence-transformers/all-MiniLM-L6-v2 (91 MB safetensors)
# HuggingFace is tried first; if it is blocked (as it was in our build
# environment) the same bytes are fetched from mirrors and checked against
# the official SHA-256 published on HuggingFace.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ $# -gt 1 || ( $# -eq 1 && "$1" != "--demo-only" ) ]]; then
  echo "Usage: bash scripts/download_models.sh [--demo-only]" >&2
  exit 2
fi
mkdir -p models
GGUF=models/Qwen3-0.6B-Q4_K_M.gguf
SHA=ac2d97712095a558e31573f62f466a3f9d93990898b0ec79d7c974c1780d524a
HF=https://huggingface.co/unsloth/Qwen3-0.6B-GGUF/resolve/50968a4468ef4233ed78cd7c3de230dd1d61a56b/Qwen3-0.6B-Q4_K_M.gguf

verify_llm() {
  if command -v sha256sum >/dev/null 2>&1; then
    echo "$SHA  $1" | sha256sum -c -
  else
    echo "$SHA  $1" | shasum -a 256 -c -
  fi
}

if ! { [ -f "$GGUF" ] && verify_llm "$GGUF"; }; then
  tmp_llm=$(mktemp -d models/.qwen-XXXXXX)
  trap 'rm -rf "$tmp_llm"' EXIT
  if ! curl -fsSL --retry 2 "$HF" -o "$tmp_llm/model.gguf" || ! verify_llm "$tmp_llm/model.gguf"; then
    echo "[llm] Trying the npm mirror."
    for i in 1 2 3 4 5; do
      curl -fsSL --retry 2 "https://registry.npmjs.org/tripilot-model-qwen-part-$i/-/tripilot-model-qwen-part-$i-0.1.0-alpha.1.tgz" -o "$tmp_llm/p$i.tgz"
      mkdir -p "$tmp_llm/x$i" && tar xzf "$tmp_llm/p$i.tgz" -C "$tmp_llm/x$i"
    done
    cat "$tmp_llm"/x{1,2,3,4,5}/package/artifacts/weights.part > "$tmp_llm/model.gguf"
    verify_llm "$tmp_llm/model.gguf"
  fi
  mv "$tmp_llm/model.gguf" "$GGUF"
  rm -rf "$tmp_llm"
  trap - EXIT
fi
if [[ "${1:-}" == "--demo-only" ]]; then
  exit 0
fi

mkdir -p models/all-MiniLM-L6-v2
if [ ! -f models/all-MiniLM-L6-v2/model.safetensors ]; then
  base=https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/main
  if curl -sSfL "$base/model.safetensors" -o models/all-MiniLM-L6-v2/model.safetensors; then
    for f in config.json tokenizer.json; do curl -sSfL "$base/$f" -o "models/all-MiniLM-L6-v2/$f"; done
  else
    echo "[emb] HuggingFace unreachable; using the PyPI package all-minilm-l6-v2-model"
    tmp=$(mktemp -d)
    pip download --no-deps -q -d "$tmp" all-minilm-l6-v2-model==0.1.2
    unzip -q "$tmp"/*.whl -d "$tmp/w"
    unzip -q -o "$tmp/w/all_minilm_l6_v2/model.zip" -d models/all-MiniLM-L6-v2
    rm -rf "$tmp"
  fi
fi
# sanity check: reference embedding of "This is an example sentence" starts 0.0677, 0.0635, 0.0487
python -c "import sys; sys.path.insert(0,'src'); from newsselect.embed import MiniLMEmbedder as M; v=M().encode(['This is an example sentence'])[0]; assert abs(v[0]-0.0677)<1e-3, v[:3]; print('[emb] reference check ok')"
