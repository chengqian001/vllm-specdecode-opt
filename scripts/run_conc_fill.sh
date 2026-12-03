#!/bin/bash
# 补齐并发维度:
#   1. 高并发基线 (c=16, c=64) —— 没有它算不出加速比
#   2. 高并发 K 扫描 (c=64, K=1,2,3,5,11) —— 检验"fixed-K 在高并发区会崩溃"
#   3. c=16 的 K 扫描
#
# 全部 200 prompts, 同一 draft backend (TRITON_ATTN), 与已有 c=1/c16/c64 数据自洽
set -u
MS=/root/rivermind-data/modelscope/models
DRAFT="$MS/deepseek-ai--dspark_qwen3_8b_block7/snapshots/master"
PIDF=/root/logs/vllm.pid
LOG=/root/logs/conc_fill.log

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

run_one () {
  local TAG="$1"; local CONC="$2"; local SPEC="$3"   # SPEC 为空 → 基线臂
  local OUTDIR="/root/results/conc/$TAG"
  mkdir -p "$OUTDIR"

  # 已有有效结果则跳过
  local SKIP
  SKIP=$(python3 - "$OUTDIR" <<'PY'
import glob, json, os, sys
fs = sorted(glob.glob(os.path.join(sys.argv[1], '*.json')))
if not fs:
    print('no'); sys.exit()
try:
    with open(fs[-1]) as f:
        j = json.load(f)
    print('yes' if j.get('completed', 0) > 0 else 'no')
except Exception:
    print('no')
PY
)
  if [ "$SKIP" = "yes" ]; then
    echo "[$TAG] 已存在, 跳过" >> "$LOG"
    cleanup
    return 0
  fi

  cleanup
  local LOGF="/root/logs/serve_${TAG}.log"
  local SP=()
  [ -n "$SPEC" ] && SP=(--speculative-config "$SPEC")

  setsid nohup vllm serve /root/qwen3-8b-fp8 --served-model-name qwen3-8b \
    --max-model-len 4096 --gpu-memory-utilization 0.85 --port 8000 \
    --attention-backend triton_attn "${SP[@]}" > "$LOGF" 2>&1 < /dev/null &
  echo $! > "$PIDF"
  disown

  local OK=0
  for i in $(seq 1 120); do
    if grep -q 'Application startup complete' "$LOGF" 2>/dev/null; then OK=1; break; fi
    if grep -qE 'Engine core initialization failed|EngineCore failed to start|APIServer pid=[0-9]+.*Traceback' "$LOGF" 2>/dev/null; then break; fi
    sleep 5
  done
  if [ "$OK" != "1" ]; then
    echo "[$TAG] SERVER_FAILED" >> "$LOG"
    cleanup
    return 1
  fi

  vllm bench serve --backend openai-chat --model qwen3-8b \
    --tokenizer /root/qwen3-8b-fp8 \
    --dataset-name custom --dataset-path /root/bench_data/gsm8k_high.jsonl \
    --num-prompts 200 --max-concurrency "$CONC" --temperature 0 --ignore-eos --output-len 256 \
    --endpoint /v1/chat/completions \
    --percentile-metrics ttft,tpot,itl --save-result \
    --result-dir "$OUTDIR" --seed 42 \
    >> "/root/logs/bench_${TAG}.log" 2>&1
  echo "[$TAG] bench rc=$? $(date '+%F %T')" >> "$LOG"
  cleanup
}

: > "$LOG"
echo "CONC_FILL_START $(date '+%F %T')" >> "$LOG"

# ① 高并发基线
run_one "c16_base" 16 ""
run_one "c64_base" 64 ""

# ② 高并发 K 扫描 (c=64 优先 —— 最能验证 fixed-K 会不会崩)
for K in 1 2 3 5 11; do
  run_one "c64_k${K}" 64 "$(python3 /root/mk_cfg.py "$DRAFT" "$K")"
done

# ③ c=16 的 K 扫描 (只补最有信息量的两端: K=3 和 K=11)
for K in 3 11; do
  run_one "c16_k${K}" 16 "$(python3 /root/mk_cfg.py "$DRAFT" "$K")"
done

echo "CONC_FILL_DONE $(date '+%F %T')" >> "$LOG"
