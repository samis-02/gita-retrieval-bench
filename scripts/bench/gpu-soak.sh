#!/bin/bash
# gpu-soak.sh — run an agent-shaped load on the card for N minutes and report whether it stayed up.
#
# Usage: gpu-soak.sh <minutes> <label> <llama-server flags...>
#   gpu-soak.sh 30 mtp3-graphs-on -m ~/llama.cpp/models/.../Swift...mtp.gguf -c 28672 -np 1 -fa on -ngl 99 ...
# Set GGML_CUDA_DISABLE_GRAPHS=1 in the environment to test with CUDA graphs off.
#
# Why this shape: the one GPU hang here (Xid 8) came at the hand-over from a 14k-token answer to
# the next prompt. So each turn writes a long answer, then the next turn appends it plus ~2k new
# tokens and reads only the new part from cache, until the context is nearly full; then it starts
# over. A fixed seed makes two runs send the same sequence, so their speeds compare request by request.
#
# Results go to $BENCH_DIR/gpu-soak/<stamp>-<label>/: server.log, gpu.csv (1 s samples), ram.csv
# (MiB available, 5 s samples), turns.csv.
# Exit 0 = ran clean, 2 = server died, CUDA error or a new Xid in the kernel log, 1 = refused or failed to start.
#
# Environment: LLAMA_SERVER (the binary), BENCH_DIR (default ~/bench), PROMPT_FILE (source code
# to review, cut into ~2k-token sections; default $BENCH_DIR/prompt-code.txt, as in
# llm-server-check.sh). Needs nvidia-smi, curl, python3 and journalctl.
set -uo pipefail

MIN=$1; LABEL=$2; shift 2
BIN=${LLAMA_SERVER:-$HOME/llama.cpp/live/bin/llama-server}
BENCH_DIR=${BENCH_DIR:-$HOME/bench}
PROMPT_FILE=${PROMPT_FILE:-$BENCH_DIR/prompt-code.txt}
PORT=8090
URL=http://127.0.0.1:$PORT
OUT=$BENCH_DIR/gpu-soak/$(date +%F-%H%M)-$LABEL
SINCE=$(date '+%F %T')

# Another session's model would share the card and spoil both runs.
if pgrep -x llama-server > /dev/null; then echo "REFUSED: a llama-server is already running"; pgrep -a llama-server; exit 1; fi
USED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
if [ "$USED" -gt 1024 ]; then echo "REFUSED: $USED MiB of VRAM already in use"; exit 1; fi

mkdir -p "$OUT"
echo "label $LABEL, $MIN min, graphs $([ "${GGML_CUDA_DISABLE_GRAPHS:-}" = 1 ] && echo off || echo on), out $OUT"
nvidia-smi --query-gpu=power.limit --format=csv,noheader | sed 's/^/power limit /'
python3 - <<'PY'
# Clock offsets exist only where LACT sets them; a machine without pynvml or offset support just says so.
try:
    from pynvml import *
    nvmlInit(); h = nvmlDeviceGetHandleByIndex(0)
    print(f"offsets core +{nvmlDeviceGetGpcClkVfOffset(h)} MHz, memory +{nvmlDeviceGetMemClkVfOffset(h)} MHz")
except Exception as e:
    print(f"offsets: not readable here ({type(e).__name__})")
PY
MAXW=$(nvidia-smi --query-gpu=power.max_limit --format=csv,noheader,nounits | cut -d. -f1)

nvidia-smi --query-gpu=timestamp,power.draw,clocks.sm,clocks.mem,temperature.gpu,utilization.gpu,clocks_event_reasons.active \
  --format=csv,noheader,nounits -lms 1000 > "$OUT/gpu.csv" &
SAMPLER=$!
# System RAM every 5 s: a model with experts in RAM, plus llama-server's RAM prompt cache, can squeeze
# a browser out of memory while the card looks fine.
( while true; do free -m | awk '/^Mem:/{print $7}' >> "$OUT/ram.csv"; sleep 5; done ) &
RAMSAMPLER=$!
"$BIN" "$@" --host 127.0.0.1 --port "$PORT" > "$OUT/server.log" 2>&1 &
SERVER=$!
cleanup() {
  kill "$SERVER" 2>/dev/null; wait "$SERVER" 2>/dev/null
  kill "$SAMPLER" "$RAMSAMPLER" 2>/dev/null; wait "$SAMPLER" "$RAMSAMPLER" 2>/dev/null
}
trap cleanup EXIT

for _ in $(seq 1 240); do
  curl -sf "$URL/health" > /dev/null 2>&1 && break
  kill -0 "$SERVER" 2>/dev/null || { echo "FAIL: server exited during load"; tail -15 "$OUT/server.log"; exit 1; }
  sleep 1
done

python3 - "$URL" "$MIN" "$OUT" "$PROMPT_FILE" <<'PY'
import json, sys, time, urllib.request
url, minutes, out = sys.argv[1], float(sys.argv[2]), sys.argv[3]
src = open(sys.argv[4]).read()
chunks = [src[i:i + 7000] for i in range(0, len(src), 7000)]   # ~2k tokens each
deadline = time.time() + minutes * 60
log = open(f"{out}/turns.csv", "w")
log.write("turn,ctx,prompt_n,prompt_tps,gen_n,gen_tps,accept\n")
turn, prompt, ctx = 0, "", 0
while time.time() < deadline:
    if ctx > 20000:
        prompt, ctx = "", 0
    prompt += f"\n\nNext file section:\n{chunks[turn % len(chunks)]}\n\nReview this section in depth and rewrite it with fixes:\n"
    body = json.dumps({"prompt": prompt, "n_predict": 3000, "ignore_eos": True, "cache_prompt": True,
                       "temperature": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0, "seed": 42 + turn}).encode()
    try:
        r = json.load(urllib.request.urlopen(urllib.request.Request(url + "/completion", body,
                      {"Content-Type": "application/json"}), timeout=600))
    except Exception as e:
        print(f"turn {turn}: FAIL after {(time.time() - deadline) / 60 + minutes:.1f} min: {e}")
        sys.exit(2)
    t = r["timings"]
    prompt += r["content"]
    ctx = t["prompt_n"] + t.get("cache_n", 0) + t["predicted_n"]
    acc = t["draft_n_accepted"] / t["draft_n"] if t.get("draft_n") else 0
    log.write(f"{turn},{ctx},{t['prompt_n']},{t['prompt_per_second']:.0f},{t['predicted_n']},"
              f"{t['predicted_per_second']:.1f},{acc:.2f}\n"); log.flush()
    turn += 1
print(f"ran {minutes:.0f} min clean: {turn} turns")
PY
RC=$?

# Speed and power, judged by the quiet floor (mean of the lowest 10%), as everywhere in this setup.
python3 - "$OUT" "$MAXW" <<'PY'
import csv, sys
out, maxw = sys.argv[1], float(sys.argv[2])
def floor(xs):
    xs = sorted(xs); k = max(1, len(xs) // 10); return sum(xs[:k]) / k
rows = list(csv.DictReader(open(f"{out}/turns.csv")))
if rows:
    g = [float(r["gen_tps"]) for r in rows]; p = [float(r["prompt_tps"]) for r in rows[1:] if int(r["prompt_n"]) > 500]
    print(f"writing t/s: floor {floor(g):.1f}, mean {sum(g)/len(g):.1f}, n={len(g)}")
    if p: print(f"reading t/s: floor {floor(p):.0f}, mean {sum(p)/len(p):.0f}")
# The laptop's driver sometimes reads an impossible 590 W; a draw above the card's maximum is a bad sample.
busy = [r for r in csv.reader(open(f"{out}/gpu.csv")) if len(r) > 5 and r[5].strip().isdigit() and int(r[5]) > 50
        and float(r[1]) <= maxw]
if busy:
    w = [float(r[1]) for r in busy]; sm = [int(r[2]) for r in busy]; tc = [int(r[4]) for r in busy]
    print(f"busy samples {len(busy)}: power mean {sum(w)/len(w):.0f} W, max {max(w):.0f} W; "
          f"core clock min {min(sm)}, max {max(sm)} MHz; temp max {max(tc)} C")
    reasons = {r[6].strip() for r in busy} - {"0x0000000000000000"}
    print(f"clock limiters seen while busy: {', '.join(sorted(reasons)) or 'none'}")
ram = [int(x) for x in open(f"{out}/ram.csv").read().split()]
if ram:
    # Per tenth of the run, so a steady fall shows as a trend rather than one low number.
    tenth = -(-len(ram) // 10)  # rounded up, so there are at most ten groups
    print(f"RAM available: lowest {min(ram)} MiB; per tenth of the run "
          + " ".join(str(min(ram[i:i + tenth])) for i in range(0, len(ram), tenth)))
PY

XID=$(journalctl -k -q --since "$SINCE" --no-pager --grep "Xid|GPU is probably locked" 2>/dev/null)
if [ -n "$XID" ]; then echo "KERNEL: $XID"; RC=2; fi
if grep -q -E "CUDA error|illegal memory access" "$OUT/server.log"; then
  echo "SERVER: $(grep -m2 -E "CUDA error|illegal memory access" "$OUT/server.log")"; RC=2
fi
[ "$RC" = 0 ] && echo "RESULT: clean" || echo "RESULT: FAILED"
exit $RC
