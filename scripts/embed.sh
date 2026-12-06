#!/bin/bash
# embed.sh — the embedding server on :8081: llama-server running bge-base-en-v1.5 on the CPU.
# scripts/retrieval-eval.sh -m bge-question calls it through the OpenAI /v1/embeddings protocol.
#
# The model is 110M parameters: a question embeds in about 70 ms on 4 CPU cores (measured
# 2026-09-30), so it stays off the GPU, whose memory the generation server (scripts/llm.sh)
# needs.
#
#   --embeddings --pooling cls   one vector per text, taken from the [CLS] token, as bge expects
#   CUDA_VISIBLE_DEVICES=""       hide the GPU from this process, so it takes no video memory
#   -c 4096 -b 512 -ub 512        bge reads at most 512 tokens per text; the longest verse is 491.
#                                 For embeddings llama-server needs -b equal to -ub
#   -t 4                          leave the other cores to the generation server's MoE experts
#   --cors-origins localhost      only pages served from this machine may call it from a
#                                 browser; see scripts/llm.sh
#
# llama-server's bge-base gives the same vectors as BAAI's own (cosine distance 0.00001 or less
# on every verse, 2026-09-30). Builds b10639 and b11524 gave bit-identical vectors for the test
# questions and a verse (2026-10-11); b12530's differ from b11524's by at most 0.00008 per
# number, cosine similarity 0.9999998 (2026-11-21).
#
# Environment: LLAMA_SERVER (the llama-server binary), MODELS_DIR (where the .gguf sits, under
# CompendiumLabs/bge-base-en-v1.5-gguf/), PORT.
set -euo pipefail
cd "$(dirname "$0")/.."
LLAMA_SERVER="${LLAMA_SERVER:-$HOME/llama.cpp/live/bin/llama-server}"
MODELS_DIR="${MODELS_DIR:-$HOME/llama.cpp/models}"
PORT="${PORT:-8081}"

export CUDA_VISIBLE_DEVICES=""
exec "$LLAMA_SERVER" \
  -m "$MODELS_DIR/CompendiumLabs/bge-base-en-v1.5-gguf/bge-base-en-v1.5-f16.gguf" \
  --alias BAAI/bge-base-en-v1.5 \
  --embeddings --pooling cls \
  -c 4096 -b 512 -ub 512 \
  -t 4 \
  --cors-origins localhost --no-cors-credentials \
  --host 127.0.0.1 --port "$PORT"
