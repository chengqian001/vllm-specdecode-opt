#!/bin/bash
# 修复 Eagle3 的 aux 层数配置
#
# 根因（源码定位）:
#   vllm/model_executor/models/qwen3_eagle3.py:202-211
#     num_aux_features = getattr(config, "num_aux_layers", None)
#     if num_aux_features is None:
#         num_aux_features = getattr(config, "num_aux_hidden_states", None)
#     if num_aux_features is None:
#         aux_ids = getattr(config, "eagle_aux_hidden_state_layer_ids", None) or ...
#         num_aux_features = len(aux_ids) if aux_ids else 3   # ← 兜底 3
#     self.fc_input_size = target_hidden_size * num_aux_features
#
#   DeepSpec 的 eagle3_qwen3_8b_ttt7 config 没有这三个字段 → 落到兜底 3
#   → fc_input_size = 4096*3 = 12288
#   但 checkpoint 的 fc.weight 是 [4096, 20480] = 4096*5  → 形状不匹配报错
#
# 解法: 显式写入 eagle_aux_hidden_state_layer_ids (5 层, 与 DSpark 的 aux 层一致)
#       DSpark 侧 vLLM 解析 target_layer_ids=[1,9,17,25,33] → (2,10,18,26,34) (+1 偏移)
#       Eagle3 用同样的 5 层, 顺序保持 (2,10,18,26,34)
set -eu
MS=/root/rivermind-data/modelscope/models
BAK=/root/config_backups
CFG="$MS/deepseek-ai--eagle3_qwen3_8b_ttt7/snapshots/master/config.json"
mkdir -p "$BAK"

if [ ! -f "$BAK/eagle3.config.json" ]; then
  cp "$CFG" "$BAK/eagle3.config.json"
fi

python3 - "$CFG" <<'PY'
import json, sys
p = sys.argv[1]
with open(p) as f:
    c = json.load(f)

# 与 DSpark 解析出的 aux 层一致: target_layer_ids=[1,9,17,25,33] -> +1 偏移
aux = [2, 10, 18, 26, 34]
print('before: eagle_aux_hidden_state_layer_ids =', c.get('eagle_aux_hidden_state_layer_ids', '<missing>'))
print('        architectures =', c.get('architectures'))
c['eagle_aux_hidden_state_layer_ids'] = aux
c['num_aux_layers'] = len(aux)
with open(p, 'w') as f:
    json.dump(c, f, indent=2)
print('after : eagle_aux_hidden_state_layer_ids =', c['eagle_aux_hidden_state_layer_ids'])
print('        num_aux_layers =', c['num_aux_layers'])
PY

echo
echo "=== 确认 fc 形状匹配 ==="
python3 - <<'PY'
from safetensors import safe_open
import glob, json
MS = '/root/rivermind-data/modelscope/models'
for tag, sub in [('eagle3', 'deepseek-ai--eagle3_qwen3_8b_ttt7'), ('dspark', 'deepseek-ai--dspark_qwen3_8b_block7')]:
    f = glob.glob('%s/%s/snapshots/master/*.safetensors' % (MS, sub))[0]
    with safe_open(f, 'pt') as sf:
        shape = sf.get_slice('fc.weight').get_shape()
    cfg = json.load(open('%s/%s/snapshots/master/config.json' % (MS, sub)))
    n = cfg.get('num_aux_layers') or len(cfg.get('eagle_aux_hidden_state_layer_ids') or cfg.get('target_layer_ids') or [])
    print('%-8s fc.weight=%s  → 需要 hidden*%d=%d  %s' % (
        tag, shape, n, 4096 * n, 'OK' if shape[1] == 4096 * n else 'MISMATCH'))
PY
