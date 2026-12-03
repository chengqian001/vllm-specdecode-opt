#!/usr/bin/env python3
"""官方低接受率负载分析: Arena-Hard / MT-Bench / Alpaca + 与代理档对比"""
import json
import glob
import os

BASE_GLOBAL = None  # 各负载自己的基线


def latest(pat, min_c=1):
    fs = sorted(glob.glob(pat))
    if not fs:
        return None
    with open(fs[-1]) as f:
        d = json.load(f)
    return d if d.get('completed', 0) >= min_c else None


def get_official(load, arm):
    return latest('/root/results/loads_official/%s/%s/*.json' % (load, arm))


def get_proxy(arm):
    return latest('/root/results/loads/lowacc/%s/*.json' % arm)


def main():
    LOADS = [('arena_hard', 'Arena-Hard (官方)'),
             ('mt_bench', 'MT-Bench (官方)'),
             ('alpaca', 'Alpaca (官方)'),
             ('lowacc', 'lowacc_proxy (自造代理档)')]
    ARMS = [('baseline', '基线'), ('dspark', 'DSpark'),
            ('dflash', 'DFlash'), ('eagle3', 'Eagle3')]

    print('=' * 104)
    print('低接受率负载: 官方口径 vs 自造代理档  (K=7 / c=1 / 100 prompts / 统一 TRITON_ATTN)')
    print('=' * 104)

    summary = []
    for load, label in LOADS:
        getter = (lambda a, l=load: get_official(l, a)) if load != 'lowacc' else get_proxy
        arms = {}
        for key, _ in ARMS:
            d = getter(key)
            if d:
                arms[key] = d
        if 'baseline' not in arms:
            print('\n%s: 无数据' % label)
            continue
        base = arms['baseline']
        n = base.get('completed', 1) or 1
        print()
        print('─' * 104)
        print('%s    基线 %9.2f tok/s | 平均输入 %.0f tok | completed=%s' % (
            label, base['output_throughput'],
            base.get('total_input_tokens', 0) / n, base.get('completed')))
        print('─' * 104)
        print('%-10s %12s %10s %10s %10s %11s %10s' % (
            '臂', '吞吐tok/s', '加速比', 'TTFT', 'TPOT', '接受长度', '接受率%'))
        for key, alabel in ARMS:
            if key not in arms:
                continue
            d = arms[key]
            sp = d['output_throughput'] / base['output_throughput']
            al = d.get('spec_decode_acceptance_length')
            ar = d.get('spec_decode_acceptance_rate')
            print('%-10s %12.2f %9.3fx %10.2f %10.3f %11s %10s' % (
                alabel, d['output_throughput'], sp, d['mean_ttft_ms'], d['mean_tpot_ms'],
                ('%.3f' % al) if al else '—', ('%.1f' % ar) if ar else '—'))
            if key == 'dspark':
                summary.append((label, d.get('spec_decode_acceptance_length', 0),
                                d.get('spec_decode_acceptance_rate', 0), sp))

    # 汇总
    print()
    print('=' * 104)
    print('【汇总: DSpark 在各低接受率负载上的表现】')
    print('=' * 104)
    print('%-28s %12s %12s %12s' % ('负载', '接受长度', '接受率%', '加速比'))
    for label, al, ar, sp in summary:
        print('%-28s %12.3f %12.1f %12.3f' % (label, al, ar, sp))

    # 与模型卡对照
    print()
    print('=' * 104)
    print('【与 Ling-3.0-dspark 模型卡的接受长度对照】')
    print('=' * 104)
    CARD = {'GSM8K': 6.40, 'MATH-500': 6.29, 'AIME 2025': 5.56, 'HumanEval': 6.57,
            'MBPP': 6.34, 'LiveCodeBench': 5.33, 'MT-Bench': 3.92, 'Alpaca': 3.51,
            'Arena-Hard-v2': 3.72}
    print('%-28s %10s %14s %14s' % ('负载', '我的接受长度', '模型卡接受长度', '差异'))
    for label, al, ar, sp in summary:
        card = None
        for k in ['MT-Bench', 'Alpaca', 'Arena-Hard-v2']:
            if k.split('-v2')[0] in label:
                card = CARD[k]
        if card:
            print('%-28s %10.3f %14.2f %13.1f%%' % (label, al, card, (al / card - 1) * 100))
        else:
            print('%-28s %10.3f %14s %14s' % (label, al, '—', '—'))
    print()
    print('  注: 模型卡是 Ling-3.0-flash-dspark (block size 8) + GPT-4 评审;')
    print('      我的是 Qwen3-8B + block size 7 + 逐位接受率(非 GPT-4 评分), 数值不可直接等同,')
    print('      但**相对排序**(chat 类负载接受率显著低于 math/code)应可对照。')

    # Eagle3 的官方 vs 代理档对照
    print()
    print('=' * 104)
    print('【Eagle3 的收益边界: 官方负载 vs 自造代理档】')
    print('=' * 104)
    print('%-28s %12s %12s %12s' % ('负载', '接受率%', 'Eagle3加速比', 'DSpark加速比'))
    for load, label in LOADS:
        getter = (lambda a, l=load: get_official(l, a)) if load != 'lowacc' else get_proxy
        base = getter('baseline')
        eag = getter('eagle3')
        dsp = getter('dspark')
        if not (base and eag and dsp):
            continue
        print('%-28s %12.1f %12.3f %12.3f' % (
            label, eag.get('spec_decode_acceptance_rate', 0),
            eag['output_throughput'] / base['output_throughput'],
            dsp['output_throughput'] / base['output_throughput']))


if __name__ == '__main__':
    main()
