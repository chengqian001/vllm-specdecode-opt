#!/bin/bash
set -u
SITE=/opt/conda/lib/python3.12/site-packages
BAK=/root/vllm_orig_backup
PATCH_DIR=/root/vllm_patch_v2
MS=/root/rivermind-data/modelscope/models
DRAFT="$MS/deepseek-ai--dspark_qwen3_8b_block7/snapshots/master"
PIDF=/root/logs/vllm.pid
BASE_OUT=/root/results/final_validation
LOG=/root/logs/final_validation.log
mkdir -p "$BASE_OUT" /root/logs
: > "$LOG"

# Build mixed short+long dataset (100 prompts: 50 gsm8k + 50 long_4k_v2 interleaved)
python3 - <<'PY'
g = open("/root/bench_data/gsm8k_high.jsonl").readlines()[:50]
l = open("/root/bench_data/long_4k_v2.jsonl").readlines()[:50]
with open("/root/bench_data/mixed_short_long.jsonl", "w") as out:
    for a, b in zip(g, l):
        out.write(a)
        out.write(b)
print("Built /root/bench_data/mixed_short_long.jsonl (100 lines)")
PY

# Run unit tests first
echo "=== [0] PYTEST UNIT TESTS ===" | tee -a "$LOG"
if ! python3 -c "import pytest" 2>/dev/null; then
  uv pip install --system --no-cache --index-url https://mirrors.cloud.tencent.com/pypi/simple pytest >/dev/null 2>&1
fi
pytest -v /root/test_decoupled_av_cost_model.py 2>&1 | tee -a "$LOG"

cleanup () {
  if [ -f "$PIDF" ]; then
    PID=$(cat "$PIDF")
    if [ -n "$PID" ] && kill -0 "$PID" 2>/dev/null; then
      kill -TERM "$PID" 2>/dev/null
      for i in $(seq 1 20); do kill -0 "$PID" 2>/dev/null || break; sleep 1; done
      kill -9 "$PID" 2>/dev/null
    fi
    rm -f "$PIDF"
  fi
  for p in $(ps -eo pid,args | awk '/[v]llm serve \/root\/qwen3-8b-fp8/ {print $1}'); do
    kill -9 "$p" 2>/dev/null
  done
  for i in $(seq 1 40); do
    USED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
    [ "$USED" -lt 1000 ] && break
    sleep 1
  done
}

apply_src () {
  local SRC="$1"
  for f in vllm/v1/worker/gpu/async_utils.py vllm/v1/worker/gpu/model_runner.py vllm/v1/worker/gpu/spec_decode/adaptive_verification.py; do
    cp "$SRC/$f" "$SITE/$f"
  done
}

finish_trap () {
  cleanup
  apply_src "$PATCH_DIR"
}
trap finish_trap EXIT

start_and_warmup () {
  local TAG="$1"; local CFG="$2"; local EXTRA_ENV="$3"
  cleanup
  local SLOG="/root/logs/serve_final_${TAG}.log"
  if [ -n "$EXTRA_ENV" ]; then
    setsid nohup env $EXTRA_ENV vllm serve /root/qwen3-8b-fp8 --served-model-name qwen3-8b \
      --max-model-len 4096 --gpu-memory-utilization 0.85 --port 8000 \
      --attention-backend triton_attn --speculative-config "$CFG" \
      > "$SLOG" 2>&1 < /dev/null &
  else
    setsid nohup vllm serve /root/qwen3-8b-fp8 --served-model-name qwen3-8b \
      --max-model-len 4096 --gpu-memory-utilization 0.85 --port 8000 \
      --attention-backend triton_attn --speculative-config "$CFG" \
      > "$SLOG" 2>&1 < /dev/null &
  fi
  echo $! > "$PIDF"
  disown
  local OK=0
  for i in $(seq 1 120); do
    if grep -q 'Application startup complete' "$SLOG" 2>/dev/null; then OK=1; break; fi
    if grep -qE 'Engine core initialization failed|EngineCore failed to start|APIServer pid=[0-9]+.*Traceback' "$SLOG" 2>/dev/null; then break; fi
    sleep 5
  done
  if [ "$OK" != "1" ]; then
    echo "[$TAG] SERVER_FAILED" | tee -a "$LOG"
    tail -n 35 "$SLOG" | tee -a "$LOG"
    return 1
  fi
  echo "[$TAG] server ready $(date '+%F %T')" | tee -a "$LOG"
  grep "Decoupled AV cost model ready" "$SLOG" | tee -a "$LOG" || true

  # Explicit JIT warmup (10 prompts, c=10, output-len 32)
  vllm bench serve --backend openai-chat --model qwen3-8b \
    --tokenizer /root/qwen3-8b-fp8 \
    --dataset-name custom --dataset-path /root/bench_data/gsm8k_high.jsonl \
    --num-prompts 10 --max-concurrency 10 --temperature 0 --ignore-eos --output-len 32 \
    --endpoint /v1/chat/completions --seed 99 \
    > /dev/null 2>&1
  echo "[$TAG] warmup done $(date '+%F %T')" | tee -a "$LOG"
  return 0
}

run_bench () {
  local ODIR="$1"; local DATA="$2"; local NP="$3"; local CONC="$4"; local NAME="$5"
  mkdir -p "$ODIR"
  rm -f "$ODIR"/*.json
  curl -s http://127.0.0.1:8000/metrics | grep -E 'vllm:spec_decode_' > "$ODIR/metrics_before.txt" 2>/dev/null || true
  vllm bench serve --backend openai-chat --model qwen3-8b \
    --tokenizer /root/qwen3-8b-fp8 \
    --dataset-name custom --dataset-path "$DATA" \
    --num-prompts "$NP" --max-concurrency "$CONC" --temperature 0 --ignore-eos --output-len 256 \
    --endpoint /v1/chat/completions \
    --percentile-metrics ttft,tpot,itl --save-result \
    --result-dir "$ODIR" --seed 42 \
    > "/root/logs/bench_final_${NAME}.log" 2>&1
  local RC=$?
  curl -s http://127.0.0.1:8000/metrics | grep -E 'vllm:spec_decode_' > "$ODIR/metrics_after.txt" 2>/dev/null || true
  echo "[$NAME] rc=$RC $(date '+%F %T')" | tee -a "$LOG"
}

CFG_OFF=$(python3 /root/mk_cfg.py "$DRAFT" 7)
CFG_AV=$(python3 /root/mk_cfg.py "$DRAFT" 7 enable_adaptive_verification=true)

# 1. Warmed-up OFF (fixed K=7)
apply_src "$BAK"
start_and_warmup off "$CFG_OFF" "" || exit 1
run_bench "$BASE_OUT/off_gsm8k_c16"      /root/bench_data/gsm8k_high.jsonl       200 16 off_gsm8k_c16
run_bench "$BASE_OUT/off_gsm8k_c64"      /root/bench_data/gsm8k_high.jsonl       200 64 off_gsm8k_c64
run_bench "$BASE_OUT/off_arena_c64"      /root/bench_data/arena_hard.jsonl       100 64 off_arena_c64
run_bench "$BASE_OUT/off_mixed_c16"      /root/bench_data/mixed_short_long.jsonl 100 16 off_mixed_c16
run_bench "$BASE_OUT/off_long4k_c16"     /root/bench_data/long_4k_v2.jsonl        59 16 off_long4k_c16

# 2. Warmed-up ORIG_AV (unmodified vLLM 0.32.0)
apply_src "$BAK"
start_and_warmup orig_av "$CFG_AV" "" || exit 1
run_bench "$BASE_OUT/orig_gsm8k_c16"     /root/bench_data/gsm8k_high.jsonl       200 16 orig_gsm8k_c16
run_bench "$BASE_OUT/orig_gsm8k_c64"     /root/bench_data/gsm8k_high.jsonl       200 64 orig_gsm8k_c64
run_bench "$BASE_OUT/orig_arena_c64"     /root/bench_data/arena_hard.jsonl       100 64 orig_arena_c64
run_bench "$BASE_OUT/orig_mixed_c16"     /root/bench_data/mixed_short_long.jsonl 100 16 orig_mixed_c16
run_bench "$BASE_OUT/orig_long4k_c16"    /root/bench_data/long_4k_v2.jsonl        59 16 orig_long4k_c16

# 3. Warmed-up OUR_DECOUPLED (patched + for_capture fix, default min_trim_gain=0.015)
apply_src "$PATCH_DIR"
start_and_warmup our_av "$CFG_AV" "" || exit 1
run_bench "$BASE_OUT/our_gsm8k_c16"      /root/bench_data/gsm8k_high.jsonl       200 16 our_gsm8k_c16
run_bench "$BASE_OUT/our_gsm8k_c64"      /root/bench_data/gsm8k_high.jsonl       200 64 our_gsm8k_c64
run_bench "$BASE_OUT/our_arena_c64"      /root/bench_data/arena_hard.jsonl       100 64 our_arena_c64
run_bench "$BASE_OUT/our_mixed_c16"      /root/bench_data/mixed_short_long.jsonl 100 16 our_mixed_c16
run_bench "$BASE_OUT/our_long4k_c16"     /root/bench_data/long_4k_v2.jsonl        59 16 our_long4k_c16

# 4. Component ablation: OUR_DECOUPLED with min_trim_gain=0.0 (pure 2D cost model, no hysteresis)
start_and_warmup our_g0 "$CFG_AV" "VLLM_AV_MIN_TRIM_GAIN=0.0" || exit 1
run_bench "$BASE_OUT/ourg0_gsm8k_c16"    /root/bench_data/gsm8k_high.jsonl       200 16 ourg0_gsm8k_c16
run_bench "$BASE_OUT/ourg0_gsm8k_c64"    /root/bench_data/gsm8k_high.jsonl       200 64 ourg0_gsm8k_c64

python3 - <<'PY' | tee -a "$LOG"
import glob, json, os, re

def parse_metrics(path):
    res = {}
    if not os.path.exists(path):
        return res
    for line in open(path):
        if line.startswith("#") or not line.strip():
            continue
        m = re.match(r'([a-zA-Z0-9_:]+)(?:\{[^}]*\})?\s+([0-9eE.+-]+)', line)
        if m:
            res[m.group(1)] = float(m.group(2))
    return res

def load_row(d):
    js = sorted(glob.glob(os.path.join(d, "*.json")))
    if not js:
        return None
    data = json.load(open(js[-1]))
    mb = parse_metrics(os.path.join(d, "metrics_before.txt"))
    ma = parse_metrics(os.path.join(d, "metrics_after.txt"))
    drafted = ma.get("vllm:spec_decode_num_draft_tokens_total", 0) - mb.get("vllm:spec_decode_num_draft_tokens_total", 0)
    accepted = ma.get("vllm:spec_decode_num_accepted_tokens_total", 0) - mb.get("vllm:spec_decode_num_accepted_tokens_total", 0)
    rate = (accepted / drafted * 100) if drafted > 0 else 0.0
    return data, drafted, accepted, rate

base = "/root/results/final_validation"
workloads = [
    ("gsm8k_c16",   "GSM8K c=16 (~200t, high-acc)", ["off", "orig", "ourg0", "our"]),
    ("gsm8k_c64",   "GSM8K c=64 (~200t, high-acc)", ["off", "orig", "ourg0", "our"]),
    ("arena_c64",   "Arena-Hard c=64 (~27% acc)",   ["off", "orig", "our"]),
    ("mixed_c16",   "Mixed Short+Long c=16",        ["off", "orig", "our"]),
    ("long4k_c16",  "Long4K_v2 c=16 (~3000t)",      ["off", "orig", "our"]),
]
names = {"off": "off (K=7)", "orig": "orig_AV (v0.32)", "ourg0": "OUR_2D (g=0)", "our": "OUR_2D (g=1.5%)"}

print("\n================ FINAL WARMED-UP BENCHMARK MATRIX ================")
for key, title, arms in workloads:
    print(f"\n--- {title} ---")
    print(f"{'ARM':<18} {'THR(tok/s)':>11} {'vs orig':>9} {'vs off':>9} {'TTFT(ms)':>9} {'TPOT(ms)':>9} {'ITL(ms)':>9} {'DRAFTED':>9} {'ACC_RATE':>9}")
    loaded = {a: load_row(f"{base}/{a}_{key}") for a in arms}
    orig_thr = loaded["orig"][0]["output_throughput"] if loaded.get("orig") else None
    off_thr = loaded["off"][0]["output_throughput"] if loaded.get("off") else None
    for a in arms:
        r = loaded.get(a)
        if not r:
            print(f"{names[a]:<18} MISSING")
            continue
        d, dr, ac, rt = r
        thr = d["output_throughput"]
        vo = f"{(thr/orig_thr-1)*100:+8.2f}%" if orig_thr else "      n/a"
        vf = f"{(thr/off_thr-1)*100:+8.2f}%" if off_thr else "      n/a"
        print(f"{names[a]:<18} {thr:>11.2f} {vo} {vf} {d['mean_ttft_ms']:>9.2f} {d['mean_tpot_ms']:>9.3f} {d['mean_itl_ms']:>9.2f} {dr:>9.0f} {rt:>8.2f}%")
PY
echo "FINAL_VALIDATION_DONE $(date '+%F %T')" | tee -a "$LOG"
