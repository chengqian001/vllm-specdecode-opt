#!/bin/bash
# 置信度调度（#47808 enable_adaptive_verification）开/关对比
#
# 对照:
#   off = 固定 K (K=7, 已实测最优)
#   on  = enable_adaptive_verification=true (置信度调度: 按 per-request 置信度分配 draft 预算)
#
# 注: speculative-config 是单个 JSON 对象 → 用 python 生成, 避开 shell 引号问题
#     adaptive verification 要求 full CUDA graphs (源码 _validate_adaptive_verification)
#     且 use_confidence_head = enable_adaptive_verification AND confidence_head is not None
#     → 只有 DSpark (有 confidence_head 权重) 才真正启用置信度调度
set -u
K="${1:-7}"
MS=/root/rivermind-data/modelscope/models
DRAFT="$MS/deepseek-ai--dspark_qwen3_8b_block7/snapshots/master"
PIDF=/root/logs/vllm.pid
mkdir -p /root/results/conf_sched/off /root/results/conf_sched/on /root/logs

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

run_one () {
  local TAG="$1"; shift
  local CFG
  if [ $# -gt 0 ]; then
    CFG=$(python3 /root/mk_cfg.py "$DRAFT" "$K" "$@")
  else
    CFG=$(python3 /root/mk_cfg.py "$DRAFT" "$K")
  fi
  echo "[$TAG] CFG=$CFG" >> /root/logs/conf_sched.log

  stop_server
  local LOG="/root/logs/conf_sched_${TAG}.log"
  setsid nohup vllm serve /root/qwen3-8b-fp8 --served-model-name qwen3-8b \
    --max-model-len 4096 --gpu-memory-utilization 0.85 --port 8000 \
    --speculative-config "$CFG" > "$LOG" 2>&1 < /dev/null &
  echo $! > "$PIDF"
  disown

  local OK=0
  for i in $(seq 1 90); do
    if grep -q 'Application startup complete' "$LOG" 2>/dev/null; then OK=1; break; fi
    if grep -qiE 'Traceback|ValueError:|RuntimeError:|AssertionError' "$LOG" 2>/dev/null; then break; fi
    sleep 5
  done
  if [ "$OK" != "1" ]; then
    echo "[$TAG] SERVER_FAILED" >> /root/logs/conf_sched.log
    grep -iE 'error|Traceback|ValueError|AssertionError|not supported|requires' "$LOG" | tail -8 >> /root/logs/conf_sched.log
    return 1
  fi
  echo "[$TAG] server ready $(date '+%F %T')" >> /root/logs/conf_sched.log

  vllm bench serve --backend openai-chat --model qwen3-8b \
    --tokenizer /root/qwen3-8b-fp8 \
    --dataset-name custom --dataset-path /root/bench_data/gsm8k_high.jsonl \
    --num-prompts 200 --max-concurrency 1 --temperature 0 --ignore-eos --output-len 256 \
    --endpoint /v1/chat/completions \
    --percentile-metrics ttft,tpot,itl --save-result \
    --result-dir "/root/results/conf_sched/$TAG" --seed 42 \
    >> "/root/logs/bench_conf_${TAG}.log" 2>&1
  echo "[$TAG] bench rc=$? $(date '+%F %T')" >> /root/logs/conf_sched.log
}

: > /root/logs/conf_sched.log
run_one off
run_one on enable_adaptive_verification=true
stop_server
echo "CONF_SCHED_DONE $(date '+%F %T')" >> /root/logs/conf_sched.log
