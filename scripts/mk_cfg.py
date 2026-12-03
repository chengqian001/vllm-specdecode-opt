#!/usr/bin/env python3
"""生成 speculative-config JSON（避开 shell 引号地狱）

用法: python3 mk_cfg.py <model_dir> <K> [key=value ...]
      python3 mk_cfg.py <model_dir> <K> method=eagle3
      python3 mk_cfg.py <model_dir> <K> method=dspark enable_adaptive_verification=true
"""
import json
import sys

model_dir = sys.argv[1]
K = int(sys.argv[2])
cfg = {
    "method": "dspark",
    "model": model_dir,
    "num_speculative_tokens": K,
}
for kv in sys.argv[3:]:
    k, v = kv.split('=', 1)
    if v.lower() in ('true', 'false'):
        cfg[k] = (v.lower() == 'true')
    elif v.lstrip('-').isdigit():
        cfg[k] = int(v)
    else:
        cfg[k] = v
print(json.dumps(cfg))
