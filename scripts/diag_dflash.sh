#!/bin/bash
# DFlash 诊断：用 method=dspark 加载 DFlash 权重
# 假设: DeepSpec 的 dflash checkpoint 实际按 DSpark 的 N 布局训练
#       (config 有 num_anchors/markov_rank/block_size, 与 dspark 同源)
#       而 vLLM 的 DFlash 路径用 1+N 布局 → 语义不匹配 → 接受率 ~0
# 验证: 若用 dspark 方法加载后接受率正常, 则证实是语义不匹配
set -u
K="${1:-7}"
MS=/root/rivermind-data/modelscope/models
DRAFT="$MS/deepseek-ai--dflash_qwen3_8b_block7/snapshots/master"
PIDF=/root/logs/vllm.pid

# 先把 DFlash 的 architectures 改回 Qwen3DSparkModel (它原本就是这个)
python3 - <<'PY'
import json
p = '/root/rivermind-data/modelscope/models/deepseek-ai--dflash_qwen3_8b_block7/snapshots/master/config.json'
with open(p) as f:
    c = json.load(f)
print('before:', c['architectures'])
c['architectures'] = ['Qwen3DSparkModel']
with open(p, 'w') as f:
    json.dump(c, f, indent=2)
print('after :', c['architectures'])
PY

if [ -f "$PIDF" ]; then kill -9 "$(cat $PIDF)" 2>/dev/null; rm -f "$PIDF"; fi
for pr in $(ps -eo pid,args | awk '/[v]llm serve \/root\/qwen3-8b-fp8/ {print $1}'); do kill -9 "$pr" 2>/dev/null; done
sleep 8

LOG=/root/logs/serve_dflash_asdspark.log
setsid nohup vllm serve /root/qwen3-8b-fp8 --served-model-name qwen3-8b \
  --max-model-len 4096 --gpu-memory-utilization 0.85 --port 8000 \
  --speculative-config "{\"method\":\"dspark\",\"model\":\"$DRAFT\",\"num_speculative_tokens\":$K}" \
  > "$LOG" 2>&1 < /dev/null &
echo $! > "$PIDF"
disown

OK=0
for i in $(seq 1 90); do
  if grep -q 'Application startup complete' "$LOG" 2>/dev/null; then OK=1; break; fi
  if grep -qiE 'Traceback|ValueError:|RuntimeError:' "$LOG" 2>/dev/null; then break; fi
  sleep 5
done

if [ "$OK" != "1" ]; then
  echo "SERVER_FAILED"
  grep -iE 'error|Traceback|ValueError' "$LOG" | tail -6
  exit 1
fi
echo "SERVER_READY"

# 打一轮短请求看接受率 (不跑完整 bench, 快速判定)
for i in 1 2 3; do
  curl -s -m 60 http://127.0.0.1:8000/v1/chat/completions \
    -H 'Content-Type: application/json' \
    -d '{"model":"qwen3-8b","messages":[{"role":"user","content":"What is 17 times 23? Think step by step."}],"max_tokens":200,"temperature":0}' \
    > /dev/null
  sleep 12
done
echo "=== 接受率 ==="
grep 'SpecDecoding metrics' "$LOG" | tail -3
