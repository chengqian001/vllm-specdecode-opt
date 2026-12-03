#!/bin/bash
# 三臂串行: 每臂独立进程 + 彻底清理 (避免 Triton cache 竞态与显存残留)
set -u
for TAG in off_triton on; do
  echo "=== START $TAG $(date '+%F %T') ===" >> /root/logs/conf_full.log
  bash /root/run_one_conf.sh "$TAG" 7
  sleep 10
done
echo "CONF_SERIAL_DONE $(date '+%F %T')" >> /root/logs/conf_full.log
