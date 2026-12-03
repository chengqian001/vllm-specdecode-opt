#!/bin/bash
# DSpark K 扫描 v2：用 PID 文件精确管理 server，避免 pkill -f 'vllm serve' 自匹配
set -u
KS="${1:-1,2,3,5,7}"
MODEL_DIR=/root/rivermind-data/modelscope/models/deepseek-ai--dspark_qwen3_8b_block7/snapshots/master
PIDF=/root/logs/vllm.pid
mkdir -p /root/results/dspark_kscan /root/logs
: > /root/logs/kscan.log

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
  # 兜底：按 /proc 精确匹配（排除本脚本自身），只杀 vllm serve 的 APIServer 进程
  for p in $(ps -eo pid,args | awk '/[v]llm serve \/root\/qwen3-8b-fp8/ {print $1}'); do
    kill -9 "$p" 2>/dev/null
  done
  sleep 8
}

for K in ${KS//,/ }; do
  echo "=== K=$K start $(date '+%F %T') ===" >> /root/logs/kscan.log
  stop_server

  setsid nohup vllm serve /root/qwen3-8b-fp8 --served-model-name qwen3-8b \
    --max-model-len 4096 --gpu-memory-utilization 0.85 --port 8000 \
    --speculative-config "{\"method\":\"dspark\",\"model\":\"$MODEL_DIR\",\"num_speculative_tokens\":$K}" \
    > "/root/logs/serve_kscan_K$K.log" 2>&1 < /dev/null &
  echo $! > "$PIDF"
  disown

  OK=0
  for i in $(seq 1 90); do
    if grep -q 'Application startup complete' "/root/logs/serve_kscan_K$K.log" 2>/dev/null; then OK=1; break; fi
    if grep -qiE 'Traceback|ValueError:|RuntimeError:' "/root/logs/serve_kscan_K$K.log" 2>/dev/null; then break; fi
    sleep 5
  done

  if [ "$OK" != "1" ]; then
    echo "K=$K SERVER_FAILED" >> /root/logs/kscan.log
    grep -iE 'error|Traceback|ValueError' "/root/logs/serve_kscan_K$K.log" | tail -8 >> /root/logs/kscan.log
    continue
  fi
  echo "K=$K server ready" >> /root/logs/kscan.log

  vllm bench serve --backend openai-chat --model qwen3-8b \
    --tokenizer /root/qwen3-8b-fp8 \
    --dataset-name custom \
    --dataset-path /root/bench_data/gsm8k_high.jsonl \
    --num-prompts 200 --max-concurrency 1 --temperature 0 --ignore-eos --output-len 256 \
    --endpoint /v1/chat/completions \
    --percentile-metrics ttft,tpot,itl --save-result \
    --result-dir /root/results/dspark_kscan --seed 42 \
    >> "/root/logs/bench_kscan_K$K.log" 2>&1
  echo "K=$K bench rc=$? $(date '+%F %T')" >> /root/logs/kscan.log
done

stop_server
echo "KSCAN_ALL_DONE $(date '+%F %T')" >> /root/logs/kscan.log
