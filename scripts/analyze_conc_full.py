#!/usr/bin/env python3
"""并发维度完整分析: K × 并发 矩阵 + 加速比 + 置信度调度

回答三个问题:
  Q1. 加速比如何随并发变化? (fixed-K 在高并发区收益缩水多少)
  Q2. 最优 K 是否随并发移动? (#47808 claim 的核心)
  Q3. 置信度调度在什么并发区间有正收益?
"""
import json
import glob
import os


def latest(pat, min_c=1):
    fs = sorted(glob.glob(pat))
    if not fs:
        return None
    with open(fs[-1]) as f:
        d = json.load(f)
    return d if d.get('completed', 0) >= min_c else None


def get_base(c):
    if c == 1:
        return latest('/root/results/baseline/*093318*.json', 200)
    return latest('/root/results/conc/c%d_base/*.json' % c, 200)


def get_k(c, k):
    if c == 1:
        return latest('/root/results/dspark_kscan_byK/dspark_K%d.json' % k, 200)
    if k == 7:
        return latest('/root/results/conc/c%d/off/*.json' % c, 200)
    return latest('/root/results/conc/c%d_k%d/*.json' % (c, k), 200)


def main():
    print('=' * 104)
    print('并发维度: K × 并发 完整矩阵  (gsm8k_high / 200 prompts / output-len 256 / DSpark)')
    print('=' * 104)

    # 基线
    print()
    print('【基线吞吐】')
    for c in [1, 16, 64]:
        b = get_base(c)
        if b:
            print('  c=%-4d %9.2f tok/s | TTFT %8.2f | TPOT %7.3f' % (
                c, b['output_throughput'], b['mean_ttft_ms'], b['mean_tpot_ms']))

    # K 矩阵
    KS = [1, 2, 3, 5, 7, 11]
    print()
    print('【吞吐 tok/s】')
    print('  %-6s %s' % ('并发', ' '.join('%12s' % ('K=%d' % k) for k in KS)))
    for c in [1, 16, 64]:
        cells = []
        for k in KS:
            d = get_k(c, k)
            cells.append('%12.2f' % d['output_throughput'] if d else '%12s' % '—')
        print('  c=%-4d %s' % (c, ' '.join(cells)))

    print()
    print('【加速比 (÷ 该并发下的基线)】')
    print('  %-6s %s' % ('并发', ' '.join('%12s' % ('K=%d' % k) for k in KS)))
    best_by_c = {}
    for c in [1, 16, 64]:
        b = get_base(c)
        if not b:
            continue
        cells = []
        best = (-1, None)
        for k in KS:
            d = get_k(c, k)
            if not d:
                cells.append('%12s' % '—')
                continue
            sp = d['output_throughput'] / b['output_throughput']
            cells.append('%11.3fx' % sp)
            if sp > best[0]:
                best = (sp, k)
        best_by_c[c] = best
        print('  c=%-4d %s' % (c, ' '.join(cells)))
        if best[1]:
            print('  %-6s └─ 最优 K=%d (%.3f×)' % ('', best[1], best[0]))

    # 接受长度
    print()
    print('【接受长度】')
    print('  %-6s %s' % ('并发', ' '.join('%12s' % ('K=%d' % k) for k in KS)))
    for c in [1, 16, 64]:
        cells = []
        for k in KS:
            d = get_k(c, k)
            cells.append('%12.3f' % d.get('spec_decode_acceptance_length', 0) if d else '%12s' % '—')
        print('  c=%-4d %s' % (c, ' '.join(cells)))

    # 置信度调度
    print()
    print('【置信度调度 off/on (K=7)】')
    print('  %-6s %14s %14s %12s %14s' % ('并发', 'off', 'on', '净收益', 'on 的最优?'))
    for c in [1, 16, 64]:
        if c == 1:
            off = latest('/root/results/conf_sched/off/*.json', 200)
            on = latest('/root/results/conf_sched/on/*.json', 200)
        else:
            off = latest('/root/results/conc/c%d/off/*.json' % c, 200)
            on = latest('/root/results/conc/c%d/on/*.json' % c, 200)
        if not (off and on):
            continue
        gain = (on['output_throughput'] / off['output_throughput'] - 1) * 100
        # 与该并发下所有固定 K 比
        b = get_base(c)
        best_fixed = 0
        for k in KS:
            d = get_k(c, k)
            if d and b:
                best_fixed = max(best_fixed, d['output_throughput'])
        beat = '★ 优于所有固定K' if best_fixed and on['output_throughput'] > best_fixed else ''
        print('  c=%-4d %14.2f %14.2f %11.2f%% %14s' % (
            c, off['output_throughput'], on['output_throughput'], gain, beat))

    # 结论
    print()
    print('=' * 104)
    print('【结论】')
    print('=' * 104)
    b1 = best_by_c.get(1)
    b16 = best_by_c.get(16)
    b64 = best_by_c.get(64)
    if b1 and b16 and b64:
        print('  1. 加速比随并发下降: c=1 %.3f× → c=16 %.3f× → c=64 %.3f×' % (b1[0], b16[0], b64[0]))
        print('  2. 最优 K: c=1 K=%d, c=16 K=%d, c=64 K=%d' % (b1[1], b16[1], b64[1]))
        if b64[1] < b1[1]:
            print('     → **最优 K 随并发升高而减小**: fixed-K 在高并发区确实该调小')
            print('        这正是 #47808 claim 的直接证据 (SGLang: "fixed-K 在高 batch 会崩")')
        else:
            print('     → 最优 K 未随并发明显移动')


if __name__ == '__main__':
    main()
