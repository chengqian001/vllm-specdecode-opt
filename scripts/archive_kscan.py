#!/usr/bin/env python3
"""K 扫描结果精确归档 + 模型对账

问题: vllm bench serve 生成的文件名不含 K, 只有时间戳。
解法: bench_kscan_K{K}.log 的最后写入时间 ≈ 该 K 压测结束时刻,
      结果文件名里的时间戳 ≈ 压测结束时刻 → 按时间戳最近邻匹配。
"""
import json
import glob
import os
import re
import datetime
import shutil

RES = '/root/results/dspark_kscan'
ARCH = '/root/results/dspark_kscan_byK'


def parse_ts(fn):
    m = re.search(r'-(\d{8})-(\d{6})\.json$', fn)
    if not m:
        return None
    return datetime.datetime.strptime(m.group(1) + m.group(2), '%Y%m%d%H%M%S').timestamp()


def main():
    os.makedirs(ARCH, exist_ok=True)
    results = sorted(glob.glob(os.path.join(RES, '*.json')))
    logs = sorted(glob.glob('/root/logs/bench_kscan_K*.log'))

    # 每个 K 的 bench 结束时间 = bench 日志 mtime
    k_times = {}
    for lg in logs:
        m = re.search(r'_K(\d+)\.log$', lg)
        if m:
            k_times[int(m.group(1))] = os.path.getmtime(lg)

    print("K -> 结果文件 映射:")
    mapping = {}
    for k, t in sorted(k_times.items()):
        best, bestd = None, 1e18
        for r in results:
            ts = parse_ts(r)
            if ts is None:
                continue
            d = abs(ts - t)
            if d < bestd:
                best, bestd = r, d
        if best and bestd < 900:  # 15 分钟内
            mapping[k] = best
            print("  K=%-3d -> %s  (Δ=%.0fs)" % (k, os.path.basename(best), bestd))
        else:
            print("  K=%-3d -> 未找到匹配结果 (最近 Δ=%.0fs)" % (k, bestd))

    # 归档: 复制成 <method>_K<k>.json 以便分析脚本识别
    print("\n归档:")
    for k, src in sorted(mapping.items()):
        dst = os.path.join(ARCH, 'dspark_K%d.json' % k)
        shutil.copy(src, dst)
        d = json.load(open(dst))
        print("  K=%-3d 吞吐=%7.2f  TPOT=%.4f  A=%.4f  acc%%=%.2f" % (
            k, d['output_throughput'], d['mean_tpot_ms'],
            d.get('spec_decode_acceptance_length', 0),
            d.get('spec_decode_acceptance_rate', 0)))

    # 检查重复
    print("\n重复检查 (吞吐完全相同的 K 对):")
    ks = sorted(mapping)
    for i in range(len(ks)):
        for j in range(i + 1, len(ks)):
            a = json.load(open(mapping[ks[i]]))
            b = json.load(open(mapping[ks[j]]))
            if abs(a['output_throughput'] - b['output_throughput']) < 1e-6:
                print("  [!] K=%d 与 K=%d 吞吐完全相同 (%.4f) —— 映射错误" % (ks[i], ks[j], a['output_throughput']))
    return mapping


if __name__ == '__main__':
    main()
