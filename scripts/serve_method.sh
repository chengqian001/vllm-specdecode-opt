#!/bin/bash
# 通用 method 臂 server（detached）—— 用法: bash /root/serve_method.sh <dspark|dflash|eagle3> <K> [extra_json]
# 例: bash /root/serve_method.sh dspark 11
#     bash /root/serve_method.sh dspark 11 '{"enable_adaptive_verification":true}'
set -u
METHOD="${1:?need method}"
K="${2:?need K}"
EXTRA="${3:-}"

MS=/root/rivermind-data/modelscope/models
case "$METHOD" in
  dspark)  DRAFT="$MS/deepseek-ai--dspark_qwen3_8b_block7/snapshots/master" ;;
  dflash)  DRAFT="$MS/deepseek-ai--dflash_qwen3_8b_block7/snapshots/master" ;;
  eagle3)  DRAFT="$MS/deepseek-ai--eagle3_qwen3_8b_ttt7/snapshots/master" ;;
  *) echo "unknown method: $METHOD"; exit 1 ;;
esac

mkdir -p /root/logs
CFG="{\"method\":\"$METHOD\",\"model\":\"$DRAFT\",\"num_speculative_tokens\":$K"
if [ -n "$EXTRA" ]; then CFG="$CFG,$EXTRA"; fi
CFG="$CFG}"

exec vllm serve /root/qwen3-8b-fp8 --served-model-name qwen3-8b \
  --max-model-len 4096 --gpu-memory-utilization 0.85 --port 8000 \
  --speculative-config "$CFG"
