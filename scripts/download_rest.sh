#!/bin/bash
# 修复版：原版用 `pgrep -f dspark_qwen3_8b_block7` 做等待条件，
# 但父进程 bash -c 的命令行里包含该字符串 → 自匹配 → 死等，DFlash/Eagle3 从未开始下载。
# 现在 DSpark 已下完（4.5G 完整），直接下载剩余两个。
source /root/env.sh
LOG=/root/download_rest.log
: > "$LOG"

download_one () {
  local repo="$1"
  echo "[$(date '+%F %T')] START $repo" >> "$LOG"
  if modelscope download --model "$repo" >> "$LOG" 2>&1; then
    echo "[$(date '+%F %T')] OK $repo" >> "$LOG"
  else
    echo "[$(date '+%F %T')] FAIL $repo" >> "$LOG"
  fi
}

download_one deepseek-ai/dflash_qwen3_8b_block7 &
P1=$!
download_one deepseek-ai/eagle3_qwen3_8b_ttt7 &
P2=$!
wait $P1 $P2

echo "[$(date '+%F %T')] ALL_DRAFTS_DONE" >> "$LOG"
echo ALL_DRAFTS_DONE
