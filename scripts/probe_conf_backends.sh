#!/bin/bash
# 置信度调度（#47808）在不同 attention backend 上的可用性探测
#
# 根因（源码定位）:
#   vllm/v1/worker/gpu/attn_utils.py: get_varlen_cudagraph_unsupported_backend
#   → 要求 builder.get_cudagraph_support() == AttentionCGSupport.ALWAYS
#     (ALWAYS 才能重放 per-request query 长度 1..max_query_len 变化的 decode cudagraph)
#   FLASH_ATTN: ALWAYS 仅当 FA3; 我们是 FA2 → UNIFORM_BATCH → 拒绝
#   TRITON_ATTN / FLEX_ATTENTION: 硬编码 ALWAYS ✅
#
# 用法: bash /root/probe_conf_backends.sh <backend> [K]
set -u
BE="${1:?need backend: triton_attn|flex_attention|flash_attn}"
K="${2:-7}"
MS=/root/rivermind-data/modelscope/models
DRAFT="$MS/deepseek-ai--dspark_qwen3_8b_block7/snapshots/master"
PIDF=/root/logs/vllm.pid
mkdir -p /root/logs /root/results/conf_sched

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
CFG=$(python3 /root/mk_cfg.py "$DRAFT" "$K" enable_adaptive_verification=true)
LOG="/root/logs/probe_conf_${BE}.log"
setsid nohup vllm serve /root/qwen3-8b-fp8 --served-model-name qwen3-8b \
  --max-model-len 4096 --gpu-memory-utilization 0.85 --port 8000 \
  --attention-backend "$BE" \
  --speculative-config "$CFG" > "$LOG" 2>&1 < /dev/null &
echo $! > "$PIDF"
disown

OK=0
for i in $(seq 1 100); do
  if grep -q 'Application startup complete' "$LOG" 2>/dev/null; then OK=1; break; fi
  if grep -qiE 'Traceback|ValueError:|RuntimeError:|AssertionError' "$LOG" 2>/dev/null; then break; fi
  sleep 5
done

if [ "$OK" != "1" ]; then
  echo "[$BE] SERVER_FAILED"
  grep -iE 'Value error|error:|not supported|allows none|requires' "$LOG" | tail -6
  exit 1
fi

echo "[$BE] SERVER_READY  $(date '+%F %T')"
grep -iE 'Using .* attention backend|adaptive|confidence' "$LOG" | head -4

# 快速验证: 3 个短请求看接受率
for i in 1 2 3; do
  curl -s -m 90 http://127.0.0.1:8000/v1/chat/completions \
    -H 'Content-Type: application/json' \
    -d '{"model":"qwen3-8b","messages":[{"role":"user","content":"What is 23 times 47? Think step by step."}],"max_tokens":200,"temperature":0}' \
    > /dev/null
  sleep 12
done
echo "=== 接受率 ($BE, adaptive verification ON) ==="
grep 'SpecDecoding metrics' "$LOG" | tail -3
