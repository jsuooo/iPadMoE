#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
# Pin the API, Qwen4 conversion, n-gram lazy lookup, and expert-cache implementation together.
revision=a105b192467c08611c1a00aec4f322bb947275ee
mkdir -p vendor
if [[ ! -d vendor/llama.cpp/.git ]]; then
  git init vendor/llama.cpp
  git -C vendor/llama.cpp remote add origin https://github.com/ggml-org/llama.cpp.git
fi
if [[ "$(git -C vendor/llama.cpp rev-parse HEAD 2>/dev/null || true)" != "$revision" ]]; then
  git -C vendor/llama.cpp fetch --depth 1 origin "$revision"
  git -C vendor/llama.cpp checkout --detach FETCH_HEAD
fi
# Fail on unexpected source instead of silently producing a different memory policy.
python3 scripts/disable-prefetch.py vendor/llama.cpp/src/llama-model.cpp
