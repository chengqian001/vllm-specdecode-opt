#!/bin/bash
# 负载维度测试: 在两个新负载上跑 基线 + DSpark + DFlash + Eagle3
#
# 设计要点:
#   1. 每个负载必须有**基线臂**(无投机) —— 否则跨负载的绝对吞吐没参照, 加速比也算不出来
#   2. 控制变量: 同一负载内各臂的 dataset/seed/输出长度/并发完全一致
#   3. 负载切换时 server 必须彻底重启(权重相同但 dataset 变了不需要重启, 但基线 vs 投机需要)
#   4. 长输入负载需要更大 max-model-len (4K prompt + 256 output → 至少 8192)
#
# 用法: bash /root/run_load_matrix.sh <dataset_path> <tag> [K]
set -u
DS="$1"; TAG="$2"; K="${3:-7}"
MS=/root/rivermind-data/modelscope/models
PIDF=/root/logs/vllm.pid
OUTDIR="/root/results/loads/$TAG"
mkdir -p "$OUTDIR" /root/logs
LOG=/root/logs/loads_matrix.log

# 长输入需要更长上下文 (prompt ~4.4K + output 256 + chat template)
# 注意 tag 是 long4k (无下划线), 之前写成 long_4k 导致走默认 4096 → 全部请求 400 Bad Request
MLEN=4096
case "$TAG" in
  long4k) MLEN=8192 ;;
  *) MLEN=4096 ;;
esac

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
  local NAME="$1"; local SPEC="$2"   # SPEC 为空 → 基线臂
  # 只有 completed>0 的结果才算有效 (上一轮失败留下的 completed=0 文件必须重跑)
  local SKIP
  SKIP=$(python3 - "$OUTDIR/$NAME" <<'PY'
import glob, json, os, sys
d = sys.argv[1]
fs = sorted(glob.glob(os.path.join(d, '*.json')))
if not fs:
    print('no')
    sys.exit()
try:
    with open(fs[-1]) as f:
        j = json.load(f)
    print('yes' if j.get('completed', 0) > 0 else 'no')
except Exception:
    print('no')
PY
)
  if [ "$SKIP" = "yes" ]; then
    echo "[$TAG/$NAME] 已存在有效结果, 跳过 $(date '+%F %T')" >> "$LOG"
    # 注意: 跳过时也必须 cleanup —— 上一臂的 server 可能还占着显存,
    # 否则下一臂会报 "Free memory < desired"
    cleanup
    return 0
  fi
  cleanup
  # 每个臂单独目录: bench 输出的文件名只有时间戳, 混在一起无法区分
  local ARMDIR="$OUTDIR/$NAME"
  mkdir -p "$ARMDIR"
  local LOGF="/root/logs/serve_${TAG}_${NAME}.log"
  # 注意: speculative-config 的 JSON 含空格, 必须用数组传递, 否则会被 word-split 截断
  local SP=()
  if [ -n "$SPEC" ]; then SP=(--speculative-config "$SPEC"); fi

  setsid nohup vllm serve /root/qwen3-8b-fp8 --served-model-name qwen3-8b \
    --max-model-len "$MLEN" --gpu-memory-utilization 0.85 --port 8000 \
    "${SP[@]}" > "$LOGF" 2>&1 < /dev/null &
  echo $! > "$PIDF"
  disown

  local OK=0
  for i in $(seq 1 120); do
    if grep -q 'Application startup complete' "$LOGF" 2>/dev/null; then OK=1; break; fi
    if grep -qE 'Engine core initialization failed|EngineCore failed to start|APIServer pid=[0-9]+.*Traceback' "$LOGF" 2>/dev/null; then break; fi
    sleep 5
  done
  if [ "$OK" != "1" ]; then
    echo "[$TAG/$NAME] SERVER_FAILED $(date '+%F %T')" >> "$LOG"
    grep -iE 'Value error|error:' "$LOGF" | tail -3 >> "$LOG"
    cleanup
    return 1
  fi
  echo "[$TAG/$NAME] server ready $(date '+%F %T')" >> "$LOG"

  vllm bench serve --backend openai-chat --model qwen3-8b \
    --tokenizer /root/qwen3-8b-fp8 \
    --dataset-name custom --dataset-path "$DS" \
    --num-prompts 100 --max-concurrency 1 --temperature 0 --ignore-eos --output-len 256 \
    --endpoint /v1/chat/completions \
    --percentile-metrics ttft,tpot,itl --save-result \
    --result-dir "$ARMDIR" --seed 42 \
    >> "/root/logs/bench_${TAG}_${NAME}.log" 2>&1
  echo "[$TAG/$NAME] bench rc=$? $(date '+%F %T')" >> "$LOG"

  # 失败检测: completed=0 说明整批请求都失败(不是有效结果) → 删掉, 避免被"已存在则跳过"误判
  local NOK
  NOK=$(python3 - "$ARMDIR" <<'PY'
import glob, json, sys
fs = sorted(glob.glob(sys.argv[1] + '/*.json'))
ok = 0
if fs:
    with open(fs[-1]) as f:
        d = json.load(f)
    ok = d.get('completed', 0)
print(ok)
PY
)
  if [ "$NOK" = "0" ] || [ -z "$NOK" ]; then
    echo "[$TAG/$NAME] 结果无效 (completed=$NOK), 删除并标记失败" >> "$LOG"
    rm -f "$ARMDIR"/*.json
  fi
  cleanup
}

D_DSPARK="$MS/deepseek-ai--dspark_qwen3_8b_block7/snapshots/master"
D_DFLASH="$MS/deepseek-ai--dflash_qwen3_8b_block7/snapshots/master"
D_EAGLE="$MS/deepseek-ai--eagle3_qwen3_8b_ttt7/snapshots/master"

echo "======== $TAG 开始 $(date '+%F %T') ========" >> "$LOG"
run_arm baseline ""
run_arm dspark  "$(python3 /root/mk_cfg.py "$D_DSPARK" "$K")"
# DFlash checkpoint 必须用 method=dspark 加载(vLLM 0.32.0 的 DFlash 实现是 1+N 布局,
# 与该 checkpoint 的 N 布局训练语义不匹配 → 接受率仅 0.2%)
run_arm dflash  "$(python3 /root/mk_cfg.py "$D_DFLASH" "$K")"
run_arm eagle3  "$(python3 /root/mk_cfg.py "$D_EAGLE" "$K" method=eagle3)"
echo "======== $TAG 全部完成 $(date '+%F %T') ========" >> "$LOG"
