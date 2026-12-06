#!/bin/bash
# llm.sh — the generation server on :8080: llama-server running Qwen3.6-35B-A3B on the GPU.
# Runs in the foreground. Extra arguments go straight to llama-server, e.g. `scripts/llm.sh -lv 4`
# for verbose logs.
#
# Tuned for an RTX 5070 Ti (16 GB). The -ncmoe split was chosen 2026-08-26 with
# scripts/bench/llm-bench-sweep.sh; memory, speed and -ub were re-measured 2026-10-11 on
# llama.cpp build b11524, -c on 2026-11-13, and memory, speed and the crash check on b12530 on
# 2026-11-21. After a new llama.cpp build, re-check memory (scripts/bench/llm-server-check.sh
# with these flags) and -ub (below).
# Other GPUs need their own numbers: re-tune with scripts/bench/llm-bench-sweep.sh, then re-check
# peak memory with this server at the real -c value, since llama-bench uses a tiny context.
#
#   -ngl 99 -ncmoe 16   every layer on the GPU, then the expert (MoE) weights of the first 16
#                       layers back to system RAM. Attention and the KV cache stay on the GPU,
#                       where the per-token work happens. The server holds 13626 MiB of the
#                       card's 15831. llm-server-check.sh reads the whole card, so its spare
#                       moves with the desktop's apps: 1574 MiB on 2026-10-11, 1481 on
#                       2026-11-13 with 722 MiB of apps, 1512 on 2026-11-21 (b12530). On 4 test
#                       questions over 10 fresh starts: ~3150 tokens/s reading, ~112 writing.
#                       Back to back on 2026-11-21, the check read its 6481-token prompt at
#                       3497 tokens/s on b12530 against 2945 on b11524.
#                       Lower -ncmoe is faster but needs more memory.
#   -c 8192             one context of 8192 tokens, shared by the 4 request slots llama-server
#                       opens by default. One RAG answer uses 2300-2800 (prompt plus reply), so
#                       about two answers can be written at the same time. Requests that
#                       together pass 8192 all fail with "Context size has been exceeded": three
#                       at once of 2236 + 2980 + 2977 tokens did, and 0 of 40 finished.
#                       -c 16384 finished 40 of 40 for 64 MiB more (13690), but the check left
#                       1421 MiB spare against 1481 at 8192 and a target of 1500. -ncmoe 17 with
#                       -c 16384 left 1912 spare and wrote 75-77 tokens/s against 79-82, one
#                       check each.
#   -ctk/-ctv q4_0      a 4-bit KV cache, to fit 8k of context in the memory left over
#   -ub 1024            the micro-batch: how many prompt tokens go through the GPU at once.
#                       llm-server-check.sh read its 6481-token prompt at 3151 tokens/s,
#                       against 2094 at 512, for 38 MiB more memory. Builds before
#                       b11511 crashed at 1024 with "CUDA error: an illegal memory access"
#                       (kernel log: Xid 31; llama.cpp issue #26609): 3 of 10 fresh starts on
#                       b10639, on the first ~2100-token RAG prompt. b11511 fixed an
#                       out-of-bounds read in the MoE matrix multiply (PR #29953). On b11524
#                       and again on b12530: 0 of 10 fresh starts, 40 of 40 answers, no Xid.
#                       If the crash comes back, drop to 512.
#   --load-mode none    read the weights into RAM up front instead of memory-mapping them:
#                       2.1x faster prompt reading than paging experts in from disk on demand
#   --cors-origins localhost --no-cors-credentials
#                       by default any website open in a browser here could call this server
#                       and read its replies. Now only pages served from this machine can
#   --reasoning off     no thinking step. RAG does its reasoning through retrieval, and with
#                       thinking on the model spent ~1300 tokens before writing a word, so a
#                       token limit could cut it off with an empty answer
#
# Environment: LLAMA_SERVER (the llama-server binary), MODELS_DIR (where the .gguf sits, under
# lmstudio-community/Qwen3.6-35B-A3B-GGUF/).
set -euo pipefail
cd "$(dirname "$0")/.."
LLAMA_SERVER="${LLAMA_SERVER:-$HOME/llama.cpp/live/bin/llama-server}"
MODELS_DIR="${MODELS_DIR:-$HOME/llama.cpp/models}"

exec "$LLAMA_SERVER" \
  -m "$MODELS_DIR/lmstudio-community/Qwen3.6-35B-A3B-GGUF/Qwen3.6-35B-A3B-Q4_K_M.gguf" \
  --alias qwen-3.6-35b \
  -c 8192 -fa on \
  -ngl 99 -ncmoe 16 \
  -ctk q4_0 -ctv q4_0 \
  -t 8 -b 1024 -ub 1024 \
  --load-mode none \
  --reasoning off \
  --cors-origins localhost --no-cors-credentials \
  --host 127.0.0.1 --port 8080 \
  "$@"
