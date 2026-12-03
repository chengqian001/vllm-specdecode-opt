#!/bin/bash
# 统一管理三个 DeepSpec draft 在 vLLM 0.32.0 上的配置适配
#
# 背景: DeepSpec checkpoint 与 vLLM 0.32.0 的架构名/字段有版本错配, 需要适配:
#   1) architectures 名: checkpoint 用新版名字, vLLM 0.32.0 注册的是旧版等价实现
#   2) Eagle3 缺 eagle_aux_hidden_state_layer_ids → vLLM 兜底成 3 层, 与 checkpoint 的 5 层不符
#
# 用法: bash /root/apply_draft_configs.sh <dspark|dflash|eagle3>
set -eu
MS=/root/rivermind-data/modelscope/models
BAK=/root/config_backups
mkdir -p "$BAK"

TARGET="${1:?need target: dspark|dflash|eagle3}"

case "$TARGET" in
  dspark)
    DIR="$MS/deepseek-ai--dspark_qwen3_8b_block7/snapshots/master"
    ARCH="Qwen3DSparkModel"
    ;;
  dflash)
    DIR="$MS/deepseek-ai--dflash_qwen3_8b_block7/snapshots/master"
    # DFlash checkpoint 原生 architectures 就是 Qwen3DSparkModel (与 DSpark 同源)
    # vLLM 0.32.0 的 DFlashDraftModel 实现用 1+N 布局, 而该 checkpoint 按 DSpark 的 N 布局训练
    # → 用 dspark 方法加载才是语义匹配的选择
    ARCH="Qwen3DSparkModel"
    ;;
  eagle3)
    DIR="$MS/deepseek-ai--eagle3_qwen3_8b_ttt7/snapshots/master"
    ARCH="Eagle3Qwen3ForCausalLM"
    ;;
  *) echo "unknown target: $TARGET"; exit 1 ;;
esac

CFG="$DIR/config.json"
[ -f "$BAK/$TARGET.config.json" ] || cp "$CFG" "$BAK/$TARGET.config.json"

python3 - "$CFG" "$ARCH" "$TARGET" <<'PY'
import json, sys
cfg_path, arch, tag = sys.argv[1], sys.argv[2], sys.argv[3]
with open(cfg_path) as f:
    c = json.load(f)
before = c.get("architectures")
c["architectures"] = [arch]
if tag == "eagle3":
    # vLLM: num_aux_features 兜底为 3, 但 checkpoint 的 fc 是 5 层 → 显式指定
    aux = [2, 10, 18, 26, 34]
    c["eagle_aux_hidden_state_layer_ids"] = aux
    c["num_aux_layers"] = len(aux)
with open(cfg_path, "w") as f:
    json.dump(c, f, indent=2)
print("[%s] architectures: %s -> %s" % (tag, before, c["architectures"]))
if tag == "eagle3":
    print("[%s] eagle_aux_hidden_state_layer_ids = %s" % (tag, c["eagle_aux_hidden_state_layer_ids"]))
PY

echo "备份: $BAK/$TARGET.config.json"
