#!/bin/bash
# 两个负载依次跑 (串行, 每臂独立 server 生命周期)
set -u
echo "LOADS_START $(date '+%F %T')" >> /root/logs/loads_matrix.log

bash /root/run_load_matrix.sh /root/bench_data/lowacc_proxy.jsonl lowacc 7
sleep 10
bash /root/run_load_matrix.sh /root/bench_data/long_4k.jsonl long4k 7

echo "LOADS_ALL_DONE $(date '+%F %T')" >> /root/logs/loads_matrix.log
