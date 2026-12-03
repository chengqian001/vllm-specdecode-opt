#!/bin/bash
# DSpark 压测 —— 终端 2 运行（DSpark server 起来之后）
source /root/env.sh
mkdir -p /root/results/dspark
if ! (echo > /dev/tcp/127.0.0.1/8000) 2>/dev/null; then
  echo "SERVER_NOT_RUNNING：8000 端口没有服务。先在终端 1 运行 bash /root/serve_dspark.sh，等出现 Application startup complete 再回来跑本脚本。"
  exit 1
fi
vllm bench serve --backend openai-chat --model qwen3-8b \
  --tokenizer /root/qwen3-8b-fp8 \
  --dataset-name custom \
  --dataset-path /root/bench_data/gsm8k_high.jsonl \
  --num-prompts 200 --max-concurrency 1 --temperature 0 --ignore-eos --output-len 256 \
  --endpoint /v1/chat/completions \
  --percentile-metrics ttft,tpot,itl --save-result --result-dir /root/results/dspark --seed 42 \
  || { echo "BENCH_FAILED"; exit 1; }
echo "完成。结果在 /root/results/dspark/"
