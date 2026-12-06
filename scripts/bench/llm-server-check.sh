#!/bin/bash
# llm-server-check.sh — start llama-server with the given flags, measure it, stop it.
#
# Usage: llm-server-check.sh [--bin path/to/llama-server] [--temp T] <llama-server flags...>
#   llm-server-check.sh -m ~/llama.cpp/models/.../model.gguf -c 65536 -ngl 99 -ncmoe 18 -fa on
#
# Why this exists: llama-bench reserves only a tiny context, so it understates memory. The real
# server reserves the whole KV cache (the model's memory of the conversation) when it starts, so
# a profile is only safe once the real server has run at the real -c value with room to spare.
#
# It sends two requests: a short prompt (writing speed on an empty context) and a long prompt
# (reading speed, then writing speed with a full-ish context), and records peak VRAM throughout.
# Runs on port 8090, so it never collides with a server on 8080.
#
# Environment: LLAMA_SERVER (the binary; --bin overrides it), BENCH_DIR (where logs go; default
# ~/bench), PROMPT_FILE (the long prompt, about 6,000 tokens of source code; default
# $BENCH_DIR/prompt-code.txt). The figures in the README used a frozen copy of llama.cpp's
# ggml/src/ggml-cuda/mmq.cu. Needs nvidia-smi, curl and python3.
set -uo pipefail

BIN=${LLAMA_SERVER:-$HOME/llama.cpp/live/bin/llama-server}
BENCH_DIR=${BENCH_DIR:-$HOME/bench}
PROMPT_FILE=${PROMPT_FILE:-$BENCH_DIR/prompt-code.txt}
if [ "${1:-}" = "--bin" ]; then BIN=$2; shift 2; fi
# Sampling temperature for the test prompts. 0 always takes the likeliest token, which is the
# fair way to judge how many tokens a speculative draft gets right.
TEMP=0.6
if [ "${1:-}" = "--temp" ]; then TEMP=$2; shift 2; fi
PORT=8090
URL=http://127.0.0.1:$PORT
LOG=$BENCH_DIR/server-check-$(date +%F-%H%M%S).log
# Usable VRAM: the card's total minus what the driver reserves for itself (472 MiB here).
read -r CARD RESERVED <<< "$(nvidia-smi --query-gpu=memory.total,memory.reserved --format=csv,noheader,nounits | tr -d ',')"
TOTAL=$((CARD - RESERVED))
mkdir -p "$BENCH_DIR"

PEAK_FILE=$(mktemp)
( while true; do
    nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits >> "$PEAK_FILE"
    sleep 0.5
  done ) &
SAMPLER=$!

START=$(date +%s)
"$BIN" "$@" --host 127.0.0.1 --port "$PORT" > "$LOG" 2>&1 &
SERVER=$!

cleanup() {
  kill "$SERVER" 2>/dev/null; wait "$SERVER" 2>/dev/null
  kill "$SAMPLER" 2>/dev/null; wait "$SAMPLER" 2>/dev/null
  rm -f "$PEAK_FILE"
}
trap cleanup EXIT

READY=0
for _ in $(seq 1 240); do
  if curl -sf "$URL/health" > /dev/null 2>&1; then READY=1; break; fi
  if ! kill -0 "$SERVER" 2>/dev/null; then break; fi
  sleep 1
done
if [ "$READY" != 1 ]; then
  echo "FAIL: server did not come up. Last log lines ($LOG):"
  tail -15 "$LOG"
  exit 1
fi
LOADED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
echo "binary:  $("$BIN" --version 2>&1 | head -1)"
echo "flags:   $*"
echo "ready in $(( $(date +%s) - START )) s, VRAM after load $LOADED of $TOTAL MiB"

# The long prompt is a frozen copy of a real llama.cpp source file (about 6,000 tokens), so the
# token mix looks like real code-reading work and every run reads the same text.
# cache_prompt=false makes the server read every prompt in full instead of reusing a cache.
python3 - "$URL" "$TEMP" "$PROMPT_FILE" <<'PY'
import json, sys, urllib.request
url, temp = sys.argv[1], float(sys.argv[2])
src = open(sys.argv[3]).read()

def ask(label, prompt, n):
    body = json.dumps({"prompt": prompt, "n_predict": n, "ignore_eos": True,
                       "cache_prompt": False, "temperature": temp}).encode()
    req = urllib.request.Request(url + "/completion", body, {"Content-Type": "application/json"})
    try:
        t = json.load(urllib.request.urlopen(req, timeout=600))["timings"]
    except Exception as e:
        print(f"{label}: FAIL {e}")
        sys.exit(1)
    line = (f"{label}: read {t['prompt_n']} tokens at {t['prompt_per_second']:.0f} t/s, "
            f"wrote {t['predicted_n']} at {t['predicted_per_second']:.1f} t/s")
    if t.get("draft_n"):
        line += f", draft accepted {t['draft_n_accepted']}/{t['draft_n']}"
    print(line)

ask("short", "Explain in plain words what a GPU kernel launch is.\n", 256)
ask("long ", "Summarise what this CUDA source file does:\n\n" + src + "\n\nSummary:", 128)
PY
RC=$?

PEAK=$(sort -n "$PEAK_FILE" | tail -1)
echo "peak VRAM $PEAK of $TOTAL MiB, headroom $((TOTAL - PEAK)) MiB (target: at least 1500)"
if grep -q -E "illegal memory access|CUDA error" "$LOG"; then
  echo "CRASH: CUDA error in $LOG"
  grep -m3 -E "illegal memory access|CUDA error" "$LOG"
  exit 2
fi
exit $RC
