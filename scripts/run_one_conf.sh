#!/bin/bash
# 置信度调度单臂运行器（一次一臂，避免 Triton compile cache 竞态）
#
# 问题背景:
#   连续跑多臂时, 切换 attention backend 会让 torch.compile 的 inductor cache
#   被并发写 → "Cubin file saved by TritonBundler not found"
#   且崩掉的 server 残留会占 40GB 显存 → 下一臂报 Free memory < desired
#   → 改成本脚本: 一次跑一臂, 臂间彻底清理 + 等显存归零
#
# 用法: bash /root/run_one_conf.sh <off|off_triton|on> [K]
set -u
TAG="${1:?need tag: off|off_triton|on}"
K="${2:-7}"
MS=/root/rivermind-data/modelscope/models
DRAFT="$MS/deepseek-ai--dspark_qwen3_8b_block7/snapshots/master"
PIDF=/root/logs/vllm.pid
OUTDIR="/root/results/conf_sched/$TAG"
mkdir -p "$OUTDIR" /root/logs

# 彻底清理: 杀进程 + 等显存归零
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
  # 等显存真正归零 (最多 40s)
  for i in $(seq 1 40); do
    USED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
    [ "$USED" -lt 1000 ] && break
    sleep 1
  done
  echo "[$TAG] 清理后显存: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)" >> /root/logs/conf_full.log
}

cleanup

case "$TAG" in
  off)        BE="";             EXTRA="" ;;
  off_triton) BE="triton_attn";  EXTRA="" ;;
  on)         BE="triton_attn";  EXTRA="enable_adaptive_verification=true" ;;
  *) echo "unknown tag: $TAG"; exit 1 ;;
esac

if [ -n "$EXTRA" ]; then
  CFG=$(python3 /root/mk_cfg.py "$DRAFT" "$K" "$EXTRA")
else
  CFG=$(python3 /root/mk_cfg.py "$DRAFT" "$K")
fi
echo "[$TAG] BE=${BE:-default} CFG=$CFG" >> /root/logs/conf_full.log

LOG="/root/logs/conf_full_${TAG}.log"
BE_ARG=""
[ -n "$BE" ] && BE_ARG="--attention-backend $BE"

setsid nohup vllm serve /root/qwen3-8b-fp8 --served-model-name qwen3-8b \
  --max-model-len 4096 --gpu-memory-utilization 0.85 --port 8000 \
  $BE_ARG --speculative-config "$CFG" > "$LOG" 2>&1 < /dev/null &
echo $! > "$PIDF"
disown

OK=0
for i in $(seq 1 120); do
  if grep -q 'Application startup complete' "$LOG" 2>/dev/null; then OK=1; break; fi
  # 只认真正的启动失败特征:
  #   - Engine core initialization failed
  #   - APIServer 层的 Traceback (pid=APIServer)
  #   - "EngineCore failed to start"
  # 注意: 不能匹配通用的 'RuntimeError:' —— TritonBundler 的 cubin 缓存重载警告
  #       虽带 RuntimeError 字样但属无害 warning (inductor 会自行 recover)
  if grep -qE 'Engine core initialization failed|EngineCore failed to start|APIServer pid=[0-9]+.*Traceback' "$LOG" 2>/dev/null; then break; fi
  sleep 5
done

if [ "$OK" != "1" ]; then
  echo "[$TAG] SERVER_FAILED" >> /root/logs/conf_full.log
  grep -iE 'Value error|error:|allows none|Cubin' "$LOG" | tail -4 >> /root/logs/conf_full.log
  cleanup
  exit 1
fi
echo "[$TAG] server ready $(date '+%F %T')" >> /root/logs/conf_full.log

vllm bench serve --backend openai-chat --model qwen3-8b \
  --tokenizer /root/qwen3-8b-fp8 \
  --dataset-name custom --dataset-path /root/bench_data/gsm8k_high.jsonl \
  --num-prompts 200 --max-concurrency 1 --temperature 0 --ignore-eos --output-len 256 \
  --endpoint /v1/chat/completions \
  --percentile-metrics ttft,tpot,itl --save-result \
  --result-dir "$OUTDIR" --seed 42 \
  >> "/root/logs/bench_conf_full_${TAG}.log" 2>&1
echo "[$TAG] bench rc=$? $(date '+%F %T')" >> /root/logs/conf_full.log
cleanup
echo "[$TAG] DONE $(date '+%F %T')" >> /root/logs/conf_full.log
