#!/bin/bash
# 基线 server（无投机解码）—— 终端 1 运行，Ctrl+C 停止
exec vllm serve /root/qwen3-8b-fp8 --served-model-name qwen3-8b \
  --max-model-len 4096 --gpu-memory-utilization 0.85 --port 8000
