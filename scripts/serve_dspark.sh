#!/bin/bash
# DSpark server（N=11，博客配置）—— 终端 1 运行
exec vllm serve /root/qwen3-8b-fp8 --served-model-name qwen3-8b \
  --max-model-len 4096 --gpu-memory-utilization 0.85 --port 8000 \
  --speculative-config '{"method":"dspark","model":"/root/rivermind-data/modelscope/models/deepseek-ai--dspark_qwen3_8b_block7/snapshots/master","num_speculative_tokens":11}'
