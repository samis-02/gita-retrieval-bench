#!/bin/bash
# retrieval-eval.sh — hit@5 of each retrieval method on tests/eval_set.json.
#
#   scripts/retrieval-eval.sh                                   # BM25 only: no server
#   scripts/retrieval-eval.sh -m bge-question bm25-translation  # needs scripts/embed.sh running
#
# Results go to results/retrieval_eval.json (git ignores results/); -o names another file.
set -euo pipefail
cd "$(dirname "$0")/.."
# Run as a module so `import gita_bench` resolves from the repo root.
exec uv run --locked python -m scripts.retrieval_eval "$@"
