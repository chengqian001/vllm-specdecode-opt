#!/bin/bash
# 并发维度: 置信度调度开/关 在不同并发下的对比
#   这是 #47808 的核心 claim —— "fixed-K 在高并发区可能崩溃, 置信度调度能救"
#   SGLang 博客结论: "动态预算的收益主要是高 batch 效应, batch 1 时打平"
#
# 设计:
#   每个并发档跑 off/on 两臂 (都用 TRITON_ATTN draft backend, 消除 backend 差异)
#   同一并发档内两臂控制变量一致
#
# 用法: bash /root/run_conc.sh <concurrency> [K]
set -u
CONC="${1:?need concurrency}"
K="${2:-7}"
MS=/root/rivermind-data/modelscope/models
DRAFT="$MS/deepseek-ai--dspark_qwen3_8b_block7/snapshots/master"
PIDF=/root/logs/vllm.pid
OUTDIR="/root/results/conc/c${CONC}"
mkdir -p "$OUTDIR/off" "$OUTDIR/on" /root/logs

cleanup () {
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
  for i in $(seq 1 40); do
    USED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
    [ "$USED" -lt 1000 ] && break
    sleep 1
  done
}

run_arm () {
  local TAG="$1"; shift
  local CFG
  if [ $# -gt 0 ]; then
    CFG=$(python3 /root/mk_cfg.py "$DRAFT" "$K" "$@")
  else
    CFG=$(python3 /root/mk_cfg.py "$DRAFT" "$K")
  fi
  echo "[c$CONC/$TAG] CFG=$CFG" >> /root/logs/conc.log

  cleanup
  local LOG="/root/logs/conc_c${CONC}_${TAG}.log"
  setsid nohup vllm serve /root/qwen3-8b-fp8 --served-model-name qwen3-8b \
    --max-model-len 4096 --gpu-memory-utilization 0.85 --port 8000 \
    --attention-backend triton_attn --speculative-config "$CFG" > "$LOG" 2>&1 < /dev/null &
  echo $! > "$PIDF"
  disown

  local OK=0
  for i in $(seq 1 120); do
    if grep -q 'Application startup complete' "$LOG" 2>/dev/null; then OK=1; break; fi
    if grep -qE 'Engine core initialization failed|EngineCore failed to start|APIServer pid=[0-9]+.*Traceback' "$LOG" 2>/dev/null; then break; fi
    sleep 5
  done
  if [ "$OK" != "1" ]; then
    echo "[c$CONC/$TAG] SERVER_FAILED" >> /root/logs/conc.log
    grep -iE 'Value error|error:' "$LOG" | tail -3 >> /root/logs/conc.log
    cleanup
    return 1
  fi
  echo "[c$CONC/$TAG] server ready $(date '+%F %T')" >> /root/logs/conc.log

  # 提示数固定 200 (与 c=1 基线臂完全一致) —— 这样跨并发档比较时只有一个变量在动(并发),
  # 不引入"样本量不同"的干扰。
  # --max-concurrency 控制的是同时在飞的请求数, 不是总请求数;
  # KV cache 只约束同时在飞的请求 (gsm8k 每请求 ~330 token, 容量 ~500x) → 200 条无压力
  local NP=200

  vllm bench serve --backend openai-chat --model qwen3-8b \
    --tokenizer /root/qwen3-8b-fp8 \
    --dataset-name custom --dataset-path /root/bench_data/gsm8k_high.jsonl \
    --num-prompts "$NP" --max-concurrency "$CONC" --temperature 0 --ignore-eos --output-len 256 \
    --endpoint /v1/chat/completions \
    --percentile-metrics ttft,tpot,itl --save-result \
    --result-dir "$OUTDIR/$TAG" --seed 42 \
    >> "/root/logs/bench_conc_c${CONC}_${TAG}.log" 2>&1
  echo "[c$CONC/$TAG] bench rc=$? $(date '+%F %T')" >> /root/logs/conc.log
  cleanup
}

run_arm off
run_arm on enable_adaptive_verification=true
echo "[c$CONC] DONE $(date '+%F %T')" >> /root/logs/conc.log
