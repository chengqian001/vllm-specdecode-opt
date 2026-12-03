#!/bin/bash
# 补齐并发维度: DFlash + Eagle3 在 c=16 / c=64 下的数据
#
# 关键点:
#   - DFlash 必须用 method="dspark" 加载 (vLLM 0.32.0 的 DFlash 实现是 1+N 布局,
#     与该 checkpoint 的 N 布局训练语义不匹配 → 接受率仅 0.2%)
#   - Eagle3 用 method="eagle3"
#   - 统一 200 prompts + 统一 TRITON_ATTN draft backend + 统一 K=7
#   → 与已有的 DSpark c=1/16/64 数据完全自洽
set -u
MS=/root/rivermind-data/modelscope/models
D_DSPARK="$MS/deepseek-ai--dspark_qwen3_8b_block7/snapshots/master"
D_DFLASH="$MS/deepseek-ai--dflash_qwen3_8b_block7/snapshots/master"
D_EAGLE="$MS/deepseek-ai--eagle3_qwen3_8b_ttt7/snapshots/master"
PIDF=/root/logs/vllm.pid
LOG=/root/logs/conc_methods.log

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

run_arm () {
  local TAG="$1"; local CONC="$2"; local SPEC="$3"
  local OUTDIR="/root/results/conc/$TAG"
  mkdir -p "$OUTDIR"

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
  setsid nohup vllm serve /root/qwen3-8b-fp8 --served-model-name qwen3-8b \
    --max-model-len 4096 --gpu-memory-utilization 0.85 --port 8000 \
    --attention-backend triton_attn --speculative-config "$SPEC" > "$LOGF" 2>&1 < /dev/null &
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
    grep -iE 'error|ValueError|AssertionError' "$LOGF" | tail -4 >> "$LOG"
    cleanup
    return 1
  fi
  echo "[$TAG] server ready $(date '+%F %T')" >> "$LOG"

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
echo "CONC_METHODS_START $(date '+%F %T')" >> "$LOG"

for C in 16 64; do
  run_arm "c${C}_dflash" "$C" "$(python3 /root/mk_cfg.py "$D_DFLASH" 7)"
  run_arm "c${C}_eagle3" "$C" "$(python3 /root/mk_cfg.py "$D_EAGLE" 7 method=eagle3)"
done

echo "CONC_METHODS_DONE $(date '+%F %T')" >> "$LOG"
