#!/bin/bash
# 用 env 前置 HF_HUB_DISABLE_XET（huggingface_hub 2.4.0 在 import 时读该常量, 运行时 setenv 太晚）
# 再跑数据构建
set -u
export HF_ENDPOINT=https://hf-mirror.com
export HF_HOME=/root/rivermind-data/hf_cache
export HF_HUB_DISABLE_XET=1
export HF_HUB_ENABLE_HF_TRANSFER=0

# 验证 xet 已关闭
python3 -c "
from huggingface_hub import constants
print('HF_HUB_DISABLE_XET =', constants.HF_HUB_DISABLE_XET)
"

exec python3 /root/build_extra_data.py
