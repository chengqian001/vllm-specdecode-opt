#!/bin/bash
# 官方低接受率负载: Arena-Hard / MT-Bench / Alpaca
#   每个负载 4 臂: 基线 / DSpark / DFlash / Eagle3, 统一 K=7, 统一 TRITON_ATTN draft backend
#   全部 100 prompts (mt_bench 实际 80 条), c=1, temperature=0, ignore_eos
#
# 目的: 用官方口径替换 lowacc_proxy (自造代理档), 让接受率数字可与模型卡/论文对齐
set -u
MS=/root/rivermind-data/modelscope/models
D_DSPARK="$MS/deepseek-ai--dspark_qwen3_8b_block7/snapshots/master"
D_DFLASH="$MS/deepseek-ai--dflash_qwen3_8b_block7/snapshots/master"
D_EAGLE="$MS/deepseek-ai--eagle3_qwen3_8b_ttt7/snapshots/master"
PIDF=/root/logs/vllm.pid
LOG=/root/logs/official_loads.log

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
  local LOAD="$1"; local NAME="$2"; local SPEC="$3"
  local OUTDIR="/root/results/loads_official/$LOAD/$NAME"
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
    echo "[$LOAD/$NAME] 已存在, 跳过" >> "$LOG"
    cleanup
    return 0
  fi

  cleanup
  local LOGF="/root/logs/serve_${LOAD}_${NAME}.log"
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
    echo "[$LOAD/$NAME] SERVER_FAILED" >> "$LOG"
    grep -iE 'error|ValueError|AssertionError' "$LOGF" | tail -4 >> "$LOG"
    cleanup
    return 1
  fi
  echo "[$LOAD/$NAME] server ready $(date '+%F %T')" >> "$LOG"

  vllm bench serve --backend openai-chat --model qwen3-8b \
    --tokenizer /root/qwen3-8b-fp8 \
    --dataset-name custom --dataset-path "/root/bench_data/$LOAD.jsonl" \
    --num-prompts 100 --max-concurrency 1 --temperature 0 --ignore-eos --output-len 256 \
    --endpoint /v1/chat/completions \
    --percentile-metrics ttft,tpot,itl --save-result \
    --result-dir "$OUTDIR" --seed 42 \
    >> "/root/logs/bench_${LOAD}_${NAME}.log" 2>&1
  echo "[$LOAD/$NAME] bench rc=$? $(date '+%F %T')" >> "$LOG"
  cleanup
}

: > "$LOG"
echo "OFFICIAL_LOADS_START $(date '+%F %T')" >> "$LOG"

for LOAD in arena_hard mt_bench alpaca; do
  run_arm "$LOAD" baseline ""
  run_arm "$LOAD" dspark  "$(python3 /root/mk_cfg.py "$D_DSPARK" 7)"
  run_arm "$LOAD" dflash  "$(python3 /root/mk_cfg.py "$D_DFLASH" 7)"
  run_arm "$LOAD" eagle3  "$(python3 /root/mk_cfg.py "$D_EAGLE" 7 method=eagle3)"
done

echo "OFFICIAL_LOADS_DONE $(date '+%F %T')" >> "$LOG"
