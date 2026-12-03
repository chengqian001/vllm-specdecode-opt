#!/usr/bin/env python3
"""负载维度分析: 短输入(gsm8k) vs 长输入(4K) vs 低接受率(代理档)

核心问题:
  1. 接受率随**上下文长度**怎么变? (长输入给 draft 更多上下文条件)
  2. 接受率随**任务熵**怎么变? (gsm8k 数学题 vs 开放写作)
  3. 加速比在不同负载下如何变化? → 决策表的第二维

对照:
  gsm8k      : p50=56 token  输入,  数学题(高接受)
  lowacc     : p50=368 token 输入,  开放写作(低接受, 代理档)
  long_4k    : p50=4375 token 输入, 长文档+写作
"""
import json
import glob
import os

BASE = {
    'gsm8k': None,      # 用 /root/results/baseline 里那份
}


def latest(pat):
    fs = sorted(glob.glob(pat))
    if not fs:
        return None
    with open(fs[-1]) as f:
        d = json.load(f)
    return d if d.get('completed') in (100, 200) else None


def collect():
    out = {}

    # gsm8k: 基线 + dspark K7 + dflash + eagle3
    b = latest('/root/results/baseline/*093318*.json')
    if b:
        out[('gsm8k', 'baseline')] = b
    d = latest('/root/results/dspark_kscan_byK/dspark_K7.json')
    if d:
        out[('gsm8k', 'dspark')] = d
    d = latest('/root/results/methods/dflash_asdspark/*.json')
    if d:
        out[('gsm8k', 'dflash')] = d
    d = latest('/root/results/methods/eagle3/*.json')
    if d:
        out[('gsm8k', 'eagle3')] = d

    # 新负载: /root/results/loads/<tag>/<arm>/*.json
    for tag in ['lowacc', 'long4k']:
        for arm in ['baseline', 'dspark', 'dflash', 'eagle3']:
            d = latest('/root/results/loads/%s/%s/*.json' % (tag, arm))
            if d:
                out[(tag, arm)] = d
    return out


LOAD_INFO = {
    'gsm8k': ('gsm8k 数学题', '~75 tok', '高接受'),
    'lowacc': ('开放写作(代理档)', '~368 tok', '低接受'),
    'long4k': ('长文档+写作', '~4375 tok', '中接受'),
}


def main():
    data = collect()
    if not data:
        print('无可用结果')
        return

    print('=' * 100)
    print('负载维度对比（K=7 / output-len 256 / c=1 / temperature=0）')
    print('=' * 100)

    for tag in ['gsm8k', 'lowacc', 'long4k']:
        arms = {k[1]: v for k, v in data.items() if k[0] == tag}
        if not arms:
            continue
        name, plen, hint = LOAD_INFO[tag]
        base = arms.get('baseline')
        print()
        print('─' * 100)
        print('负载: %s   输入长度 %s   预期 %s' % (name, plen, hint))
        print('─' * 100)
        print('%-10s %11s %9s %9s %10s %9s %10s %9s %8s' % (
            '臂', '吞吐tok/s', '加速比', 'TTFT', 'TPOT', 'ITL', '接受长度', '接受率%', '每轮draft'))
        for arm in ['baseline', 'dspark', 'dflash', 'eagle3']:
            if arm not in arms:
                continue
            d = arms[arm]
            al = d.get('spec_decode_acceptance_length')
            ar = d.get('spec_decode_acceptance_rate')
            nd = d.get('spec_decode_num_drafts')
            dt = d.get('spec_decode_draft_tokens')
            pd = ('%.2f' % (dt / nd)) if (nd and dt) else '—'
            sp = (d['output_throughput'] / base['output_throughput']) if base else 0
            print('%-10s %11.2f %8.3fx %9.2f %10.3f %9.2f %10s %9s %8s' % (
                arm, d['output_throughput'], sp, d['mean_ttft_ms'], d['mean_tpot_ms'],
                d.get('mean_itl_ms', 0),
                ('%.3f' % al) if al else '—', ('%.1f' % ar) if ar else '—', pd))
        if base:
            print('  控制变量: in=%s out=%s completed=%s' % (
                base.get('total_input_tokens'), base.get('total_output_tokens'),
                base.get('completed')))

    # 汇总: 接受率 vs 负载特征
    print()
    print('=' * 100)
    print('跨负载汇总（DSpark K=7）')
    print('=' * 100)
    print('%-22s %12s %10s %12s %12s %12s' % (
        '负载', '输入tok', '接受长度', '接受率%', 'TPOT', '加速比'))
    for tag in ['gsm8k', 'lowacc', 'long4k']:
        arms = {k[1]: v for k, v in data.items() if k[0] == tag}
        if 'dspark' not in arms:
            continue
        d = arms['dspark']
        base = arms.get('baseline')
        name, _, _ = LOAD_INFO[tag]
        in_tok = d.get('total_input_tokens', 0)
        n = d.get('completed', 1) or 1
        print('%-22s %12d %10.3f %12.1f %12.3f %12.3f' % (
            name, in_tok // n,
            d.get('spec_decode_acceptance_length', 0),
            d.get('spec_decode_acceptance_rate', 0),
            d['mean_tpot_ms'],
            (d['output_throughput'] / base['output_throughput']) if base else 0))


if __name__ == '__main__':
    main()
