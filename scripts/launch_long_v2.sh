#!/bin/bash
# 长输入 v2 负载重测（语义连续版）
set -u
exec bash /root/run_load_matrix.sh /root/bench_data/long_4k_v2.jsonl long4k_v2 7
