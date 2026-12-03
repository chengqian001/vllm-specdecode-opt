#!/bin/bash
# 置信度调度开/关 完整对比 (TRITON_ATTN draft backend)
#   off = 固定 K=7, FLASH_ATTN draft backend (之前的基线配置)
#   on  = enable_adaptive_verification=true, 需要 TRITON_ATTN (FA2 不支持可变 query 长度 cudagraph)
#
# ★ 重要: 两臂的 attention backend 不同 (off=FA2, on=TRITON) → 吞吐对比含 backend 差异
#   → 因此额外加一个 "off + TRITON_ATTN" 臂, 隔离出 backend 差异, 得到纯粹的调度收益
#
# 用法: bash /root/run_conf_full.sh
set -u
K="${1:-7}"
MS=/root/rivermind-data/modelscope/models
DRAFT="$MS/deepseek-ai--dspark_qwen3_8b_block7/snapshots/master"
PIDF=/root/logs/vllm.pid
mkdir -p /root/logs

for D in off on off_triton; do mkdir -p "/root/results/conf_sched/$D"; done

stop_server () {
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
  sleep 8
}

run_arm () {
  local TAG="$1"; local BE="$2"; shift 2
  local CFG
  if [ $# -gt 0 ]; then
    CFG=$(python3 /root/mk_cfg.py "$DRAFT" "$K" "$@")
  else
    CFG=$(python3 /root/mk_cfg.py "$DRAFT" "$K")
  fi
  echo "[$TAG] BE=$BE CFG=$CFG" >> /root/logs/conf_full.log

  stop_server
  local LOG="/root/logs/conf_full_${TAG}.log"
  local BE_ARG=""
  if [ -n "$BE" ]; then BE_ARG="--attention-backend $BE"; fi
  setsid nohup vllm serve /root/qwen3-8b-fp8 --served-model-name qwen3-8b \
    --max-model-len 4096 --gpu-memory-utilization 0.85 --port 8000 \
    $BE_ARG --speculative-config "$CFG" > "$LOG" 2>&1 < /dev/null &
  echo $! > "$PIDF"
  disown

  local OK=0
  for i in $(seq 1 100); do
    if grep -q 'Application startup complete' "$LOG" 2>/dev/null; then OK=1; break; fi
    if grep -qiE 'Traceback|ValueError:|RuntimeError:|AssertionError' "$LOG" 2>/dev/null; then break; fi
    sleep 5
  done
  if [ "$OK" != "1" ]; then
    echo "[$TAG] SERVER_FAILED" >> /root/logs/conf_full.log
    grep -iE 'Value error|error:|allows none' "$LOG" | tail -4 >> /root/logs/conf_full.log
    return 1
  fi
  echo "[$TAG] server ready $(date '+%F %T')" >> /root/logs/conf_full.log

  vllm bench serve --backend openai-chat --model qwen3-8b \
    --tokenizer /root/qwen3-8b-fp8 \
    --dataset-name custom --dataset-path /root/bench_data/gsm8k_high.jsonl \
    --num-prompts 200 --max-concurrency 1 --temperature 0 --ignore-eos --output-len 256 \
    --endpoint /v1/chat/completions \
    --percentile-metrics ttft,tpot,itl --save-result \
    --result-dir "/root/results/conf_sched/$TAG" --seed 42 \
    >> "/root/logs/bench_conf_full_${TAG}.log" 2>&1
  echo "[$TAG] bench rc=$? $(date '+%F %T')" >> /root/logs/conf_full.log
}

: > /root/logs/conf_full.log
run_arm off        ""                                  # 固定 K=7, FA2 draft backend (原基线)
run_arm off_triton triton_attn                        # 固定 K=7, TRITON draft backend (隔离 backend 差异)
run_arm on         triton_attn enable_adaptive_verification=true   # 置信度调度 + TRITON
stop_server
echo "CONF_FULL_DONE $(date '+%F %T')" >> /root/logs/conf_full.log
