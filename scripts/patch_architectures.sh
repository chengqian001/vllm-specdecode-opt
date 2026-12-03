#!/bin/bash
# 修复 DeepSpec checkpoint 的 architectures 架构名 → vLLM 0.32.0 认的名字
#
# 背景（实测挖到的完整链路）:
#   vLLM 0.32.0 registry:
#     "Qwen3DSparkModel"        -> qwen3_dspark.Qwen3DSparkForCausalLM   ✅ DSpark 能跑
#     "DFlashDraftModel"        -> qwen3_dflash.DFlashQwen3ForCausalLM   ✅ DFlash 应用这个
#     "Eagle3Qwen3ForCausalLM"  -> qwen3_eagle3.Eagle3Qwen3ForCausalLM   ✅ Eagle3 应用这个
#
#   DeepSpec checkpoint 用的却是更新的名字:
#     dflash  -> "DFlashQwen3DSparkModel"   (vLLM 0.32.0 未注册)
#     eagle3  -> "Qwen3Eagle3Model"         (vLLM 0.32.0 未注册)
#
#   vLLM 内部继承关系证明两者等价:
#     class Qwen3DSparkModel(DFlashQwen3Model)   # DSpark = DFlash backbone + Markov/confidence 头
#
# 处置: 备份原 config, 改写 architectures, 并在同目录留一份 provenance 记录
set -eu
MS=/root/rivermind-data/modelscope/models
BAK=/root/config_backups
mkdir -p "$BAK"

patch () {
  local DIR="$1"; local NEWARCH="$2"; local TAG="$3"
  local CFG="$DIR/config.json"
  if [ ! -f "$CFG" ]; then echo "SKIP $TAG: no config.json"; return; fi
  if [ -f "$BAK/$TAG.config.json" ]; then
    echo "SKIP $TAG: already patched"
  else
    cp "$CFG" "$BAK/$TAG.config.json"
    python3 - "$CFG" "$NEWARCH" <<'PY'
import json, sys
cfg_path, new_arch = sys.argv[1], sys.argv[2]
with open(cfg_path) as f:
    cfg = json.load(f)
old = cfg.get("architectures")
cfg["architectures"] = [new_arch]
with open(cfg_path, "w") as f:
    json.dump(cfg, f, indent=2)
print("   architectures: %s -> %s" % (old, cfg["architectures"]))
PY
  fi
}

echo "=== 备份并改写 architectures ==="
patch "$MS/deepseek-ai--dflash_qwen3_8b_block7/snapshots/master" "DFlashDraftModel" "dflash"
patch "$MS/deepseek-ai--eagle3_qwen3_8b_ttt7/snapshots/master" "Eagle3Qwen3ForCausalLM" "eagle3"
# DSpark 保持 Qwen3DSparkModel 不动, 但也备份一份以便回滚
if [ ! -f "$BAK/dspark.config.json" ]; then
  cp "$MS/deepseek-ai--dspark_qwen3_8b_block7/snapshots/master/config.json" "$BAK/dspark.config.json"
fi

echo
echo "=== 改写后确认 ==="
for m in dflash_qwen3_8b_block7 dspark_qwen3_8b_block7 eagle3_qwen3_8b_ttt7; do
  printf '%-28s ' "$m"
  python3 -c "
import json
print(json.load(open('$MS/deepseek-ai--$m/snapshots/master/config.json'))['architectures'])
"
done

echo
echo "备份在 $BAK"
