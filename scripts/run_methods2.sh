#!/bin/bash
# DFlash (用 dspark 方法加载) + Eagle3 完整臂
set -u
K="${1:-7}"
MS=/root/rivermind-data/modelscope/models
PIDF=/root/logs/vllm.pid
mkdir -p /root/results/methods/dflash_asdspark /root/results/methods/eagle3 /root/logs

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
  local TAG="$1"; local DRAFT="$2"; local METHOD="$3"; local OUTDIR="$4"
  stop_server
  local LOG="/root/logs/serve_${TAG}.log"
  setsid nohup vllm serve /root/qwen3-8b-fp8 --served-model-name qwen3-8b \
    --max-model-len 4096 --gpu-memory-utilization 0.85 --port 8000 \
    --speculative-config "{\"method\":\"$METHOD\",\"model\":\"$DRAFT\",\"num_speculative_tokens\":$K}" \
    > "$LOG" 2>&1 < /dev/null &
  echo $! > "$PIDF"
  disown

  local OK=0
  for i in $(seq 1 90); do
    if grep -q 'Application startup complete' "$LOG" 2>/dev/null; then OK=1; break; fi
    if grep -qiE 'Traceback|ValueError:|RuntimeError:|AssertionError' "$LOG" 2>/dev/null; then break; fi
    sleep 5
  done
  if [ "$OK" != "1" ]; then
    echo "[$TAG] SERVER_FAILED" >> /root/logs/methods2.log
    grep -iE 'error|Traceback|ValueError|AssertionError' "$LOG" | tail -8 >> /root/logs/methods2.log
    return 1
  fi
  echo "[$TAG] server ready $(date '+%F %T')" >> /root/logs/methods2.log

  vllm bench serve --backend openai-chat --model qwen3-8b \
    --tokenizer /root/qwen3-8b-fp8 \
    --dataset-name custom --dataset-path /root/bench_data/gsm8k_high.jsonl \
    --num-prompts 200 --max-concurrency 1 --temperature 0 --ignore-eos --output-len 256 \
    --endpoint /v1/chat/completions \
    --percentile-metrics ttft,tpot,itl --save-result \
    --result-dir "$OUTDIR" --seed 42 \
    >> "/root/logs/bench_${TAG}.log" 2>&1
  echo "[$TAG] bench rc=$? $(date '+%F %T')" >> /root/logs/methods2.log
}

: > /root/logs/methods2.log
# DFlash: checkpoint 按 DSpark 的 N 布局训练, 必须用 dspark 方法加载
run_arm dflash_asdspark "$MS/deepseek-ai--dflash_qwen3_8b_block7/snapshots/master" dspark "/root/results/methods/dflash_asdspark"
# Eagle3: 修正 architectures + aux 层数后
run_arm eagle3 "$MS/deepseek-ai--eagle3_qwen3_8b_ttt7/snapshots/master" eagle3 "/root/results/methods/eagle3"
stop_server
echo "METHODS2_ALL_DONE $(date '+%F %T')" >> /root/logs/methods2.log
