#!/bin/bash
# llm-bench-sweep.sh — find the best --n-cpu-moe value for a model on this card.
#
# WHAT IT DOES
#   Runs llama-bench once per -ncmoe value, recording prompt-processing speed (pp),
#   token-generation speed (tg), and PEAK VRAM for each. Each value runs in its own
#   process, so if one runs out of memory the rest still complete.
#
# WHY -ncmoe AND NOT A LOW -ngl
#   A layer has a small busy part (attention + KV cache, runs every token) and a big
#   lazy part (the experts, only a fraction fire per token). A low -ngl splits by whole
#   layer and hands the CPU both. -ngl 99 -ncmoe N puts everything on the GPU, then
#   pushes only the expert weights of the first N layers back to system RAM.
#
#   LOWER N = more experts on the GPU = faster, until VRAM runs out.
#
# USAGE
#   llm-bench-sweep.sh [model.gguf] [ncmoe list] [outfile]
#   llm-bench-sweep.sh                       # defaults: Qwen3.6, "32 28 24 20 16"
#
# Environment: LLAMA_DIR (a llama.cpp checkout whose live/ links to the current build, with
# models/ beside it; default ~/llama.cpp), LLAMA_BENCH (the llama-bench binary), BENCH_DIR
# (where results go; default ~/bench). Needs nvidia-smi and python3.
set -uo pipefail

LLAMA_DIR=${LLAMA_DIR:-$HOME/llama.cpp}
BIN=${LLAMA_BENCH:-$LLAMA_DIR/live/bin/llama-bench}
MODEL=${1:-$LLAMA_DIR/models/lmstudio-community/Qwen3.6-35B-A3B-GGUF/Qwen3.6-35B-A3B-Q4_K_M.gguf}
LIST=${2:-"32 28 24 20 16"}
OUT=${3:-${BENCH_DIR:-$HOME/bench}/sweep-$(date +%F-%H%M).txt}

mkdir -p "$(dirname "$OUT")"
{
  echo "=== n-cpu-moe sweep $(date -Is) ==="
  echo "model:  $(basename "$MODEL")"
  echo "binary: $BIN"
  echo "fixed:  -ngl 99 -fa 1 -t 8 -b 1024 -ub 1024 -ctk q4_0 -ctv q4_0 -lm none -p 512 -n 128 -r 2"
  echo
  printf "%-8s %12s %12s %12s\n" "ncmoe" "pp512 t/s" "tg128 t/s" "peakVRAM MiB"
  printf "%-8s %12s %12s %12s\n" "-----" "---------" "---------" "------------"
} > "$OUT"

for N in $LIST; do
  # sample VRAM in the background while this config runs
  PEAK_FILE=$(mktemp)
  ( while true; do
      nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits >> "$PEAK_FILE"
      sleep 1
    done ) &
  SAMPLER=$!

  RES=$("$BIN" -m "$MODEL" -ngl 99 -ncmoe "$N" -fa 1 -t 8 -b 1024 -ub 1024 \
        -ctk q4_0 -ctv q4_0 -lm none -p 512 -n 128 -r 2 -o jsonl 2>/dev/null)
  RC=$?

  kill $SAMPLER 2>/dev/null; wait $SAMPLER 2>/dev/null
  PEAK=$(sort -n "$PEAK_FILE" | tail -1)
  rm -f "$PEAK_FILE"

  if [ $RC -ne 0 ] || [ -z "$RES" ]; then
    printf "%-8s %12s %12s %12s\n" "$N" "FAILED" "(out of VRAM?)" "$PEAK" >> "$OUT"
    continue
  fi

  # llama-bench jsonl: one object per test. n_prompt>0 = prompt processing,
  # n_gen>0 = token generation. avg_ts is the tokens/sec figure for that row.
  read -r PP TG <<< "$(printf '%s' "$RES" | python3 -c "
import sys, json
pp = tg = 0.0
for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    d = json.loads(line)
    if d.get('n_prompt'):
        pp = d['avg_ts']
    elif d.get('n_gen'):
        tg = d['avg_ts']
print(f'{pp:.1f} {tg:.1f}')
")"

  printf "%-8s %12s %12s %12s\n" "$N" "$PP" "$TG" "$PEAK" >> "$OUT"
done

echo >> "$OUT"
echo "Pick the LOWEST ncmoe whose peak VRAM leaves headroom for the desktop" >> "$OUT"
echo "(an RTX 5070 Ti: 15831 MiB usable; a Linux desktop idles around 850 MiB)." >> "$OUT"
cat "$OUT"
