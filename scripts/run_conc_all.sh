#!/bin/bash
# 并发维度: c=16 / c=64, 每档 off/on 两臂 (固定 200 prompts)
# c=1 的基线数据已存在 (/root/results/conf_sched/{off,on}), 无需重跑
set -u
echo "CONC_START $(date '+%F %T')" >> /root/logs/conc.log
bash /root/run_conc.sh 16 7
sleep 10
bash /root/run_conc.sh 64 7
echo "CONC_ALL_DONE $(date '+%F %T')" >> /root/logs/conc.log
