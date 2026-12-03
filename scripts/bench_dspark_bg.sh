#!/bin/bash
# DSpark 压测（detached 版）—— SSH 断开也不会被杀
source /root/env.sh
mkdir -p /root/results/dspark /root/logs
if ! (echo > /dev/tcp/127.0.0.1/8000) 2>/dev/null; then
  echo "SERVER_NOT_RUNNING" > /root/logs/bench_dspark.status
  exit 1
fi
echo "RUNNING $(date '+%F %T')" > /root/logs/bench_dspark.status
vllm bench serve --backend openai-chat --model qwen3-8b \
  --tokenizer /root/qwen3-8b-fp8 \
  --dataset-name custom \
  --dataset-path /root/bench_data/gsm8k_high.jsonl \
  --num-prompts 200 --max-concurrency 1 --temperature 0 --ignore-eos --output-len 256 \
  --endpoint /v1/chat/completions \
  --percentile-metrics ttft,tpot,itl --save-result --result-dir /root/results/dspark --seed 42 \
  > /root/logs/bench_dspark.log 2>&1
echo "DONE $(date '+%F %T') rc=$?" >> /root/logs/bench_dspark.status
