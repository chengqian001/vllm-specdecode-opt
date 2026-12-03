#!/bin/bash
# 在不同负载上跑 DSpark K=7（验证负载分档 + 长输入维度）
# 用法: bash /root/run_loads.sh <dataset> <tag> [K]
set -u
DS="$1"; TAG="$2"; K="${3:-7}"
MS=/root/rivermind-data/modelscope/models
DRAFT="$MS/deepseek-ai--dspark_qwen3_8b_block7/snapshots/master"
PIDF=/root/logs/vllm.pid
OUTDIR="/root/results/loads/$TAG"
mkdir -p "$OUTDIR" /root/logs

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

stop_server
CFG=$(python3 /root/mk_cfg.py "$DRAFT" "$K")
LOG="/root/logs/serve_load_$TAG.log"
setsid nohup vllm serve /root/qwen3-8b-fp8 --served-model-name qwen3-8b \
  --max-model-len 8192 --gpu-memory-utilization 0.85 --port 8000 \
  --speculative-config "$CFG" > "$LOG" 2>&1 < /dev/null &
echo $! > "$PIDF"
disown

OK=0
for i in $(seq 1 90); do
  if grep -q 'Application startup complete' "$LOG" 2>/dev/null; then OK=1; break; fi
  if grep -qiE 'Traceback|ValueError:|RuntimeError:' "$LOG" 2>/dev/null; then break; fi
  sleep 5
done
if [ "$OK" != "1" ]; then
  echo "[$TAG] SERVER_FAILED" >> /root/logs/loads.log
  grep -iE 'error|Traceback|ValueError' "$LOG" | tail -6 >> /root/logs/loads.log
  exit 1
fi
echo "[$TAG] server ready $(date '+%F %T')" >> /root/logs/loads.log

vllm bench serve --backend openai-chat --model qwen3-8b \
  --tokenizer /root/qwen3-8b-fp8 \
  --dataset-name custom --dataset-path "$DS" \
  --num-prompts 100 --max-concurrency 1 --temperature 0 --ignore-eos --output-len 256 \
  --endpoint /v1/chat/completions \
  --percentile-metrics ttft,tpot,itl --save-result \
  --result-dir "$OUTDIR" --seed 42 \
  >> "/root/logs/bench_load_$TAG.log" 2>&1
echo "[$TAG] bench rc=$? $(date '+%F %T')" >> /root/logs/loads.log
stop_server
echo "LOAD_${TAG}_DONE $(date '+%F %T')" >> /root/logs/loads.log
