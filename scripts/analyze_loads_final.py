#!/usr/bin/env python3
"""最终负载维度汇总: 三负载 × 四方法 + v1/v2 方法论对照"""
import json
import glob
import os


def latest(pat):
    fs = sorted(glob.glob(pat))
    if not fs:
        return None
    with open(fs[-1]) as f:
        d = json.load(f)
    return d if d.get('completed', 0) > 0 else None


def collect():
    out = {}

    def put(tag, arm, d):
        if d:
            out[(tag, arm)] = d

    # gsm8k (200 prompts)
    b = latest('/root/results/baseline/*093318*.json')
    if b:
        b = dict(b)
        b['_completed'] = 200
    put('gsm8k', 'baseline', b)
    put('gsm8k', 'dspark', latest('/root/results/dspark_kscan_byK/dspark_K7.json'))
    put('gsm8k', 'dflash', latest('/root/results/methods/dflash_asdspark/*.json'))
    put('gsm8k', 'eagle3', latest('/root/results/methods/eagle3/*.json'))

    for tag in ['lowacc', 'long4k', 'long4k_v2']:
        for arm in ['baseline', 'dspark', 'dflash', 'eagle3']:
            put(tag, arm, latest('/root/results/loads/%s/%s/*.json' % (tag, arm)))
    return out


LOAD_INFO = {
    'gsm8k': ('gsm8k 数学题', '~74 tok', '高接受'),
    'lowacc': ('开放写作(代理档)', '~383 tok', '低接受'),
    'long4k': ('长文档+写作 v1', '~4389 tok', '语义不连续'),
    'long4k_v2': ('长文档+续写/问答 v2', '~3003 tok', '语义连续'),
}


def main():
    data = collect()
    if not data:
        print('无可用结果')
        return

    print('=' * 104)
    print('负载维度完整矩阵  (K=7 / output-len 256 / c=1 / temperature=0)')
    print('=' * 104)

    for tag in ['gsm8k', 'lowacc', 'long4k', 'long4k_v2']:
        arms = {k[1]: v for k, v in data.items() if k[0] == tag}
        if not arms:
            continue
        name, plen, hint = LOAD_INFO[tag]
        base = arms.get('baseline')
        print()
        print('─' * 104)
        print('负载: %-24s 输入 %-10s %s' % (name, plen, hint))
        print('─' * 104)
        print('%-11s %11s %9s %9s %9s %9s %10s %9s' % (
            '臂', '吞吐tok/s', '加速比', 'TTFT', 'TPOT', 'ITL', '接受长度', '接受率%'))
        for arm in ['baseline', 'dspark', 'dflash', 'eagle3']:
            if arm not in arms:
                continue
            d = arms[arm]
            al = d.get('spec_decode_acceptance_length')
            ar = d.get('spec_decode_acceptance_rate')
            sp = (d['output_throughput'] / base['output_throughput']) if base else 0
            print('%-11s %11.2f %8.3fx %9.2f %9.3f %9.2f %10s %9s' % (
                arm, d['output_throughput'], sp, d['mean_ttft_ms'], d['mean_tpot_ms'],
                d.get('mean_itl_ms', 0),
                ('%.3f' % al) if al else '—', ('%.1f' % ar) if ar else '—'))
        if base:
            n = base.get('completed', 1) or 1
            print('  控制变量: in=%s out=%s completed=%s 平均输入 %d tok' % (
                base.get('total_input_tokens'), base.get('total_output_tokens'),
                base.get('completed'), base.get('total_input_tokens', 0) // n))

    # 方法论对照
    print()
    print('=' * 104)
    print('★ 方法论对照: 长输入 v1(语义不连续) vs v2(语义连续) —— 同样量级的输入长度')
    print('=' * 104)
    v1 = data.get(('long4k', 'dspark'))
    v2 = data.get(('long4k_v2', 'dspark'))
    b1 = data.get(('long4k', 'baseline'))
    b2 = data.get(('long4k_v2', 'baseline'))
    if v1 and v2:
        print('%-28s %10s %12s %12s %12s' % ('', '输入tok', '接受长度', '接受率%', '加速比'))
        for tag, d, b, lbl in [('long4k_v1', v1, b1, 'v1 语义不连续'),
                               ('long4k_v2', v2, b2, 'v2 语义连续')]:
            n = d.get('completed', 1) or 1
            print('%-28s %10d %12.3f %12.1f %12.3f' % (
                lbl, d.get('total_input_tokens', 0) // n,
                d.get('spec_decode_acceptance_length', 0),
                d.get('spec_decode_acceptance_rate', 0),
                (d['output_throughput'] / b['output_throughput']) if b else 0))
        dl = (v2.get('spec_decode_acceptance_length', 0) /
              max(v1.get('spec_decode_acceptance_length', 1e-9), 1e-9) - 1)
        dr = (v2.get('spec_decode_acceptance_rate', 0) /
              max(v1.get('spec_decode_acceptance_rate', 1e-9), 1e-9) - 1)
        print()
        print('  → v2 相对 v1: 接受长度 %+.1f%%, 接受率 %+.1f%%' % (dl * 100, dr * 100))
        print('  → **结论: 长输入的低接受率是负载设计问题(输出不依赖输入), 不是长上下文的固有问题**')

    # 决策规则
    print()
    print('=' * 104)
    print('★ 决策规则（从实测归纳）')
    print('=' * 104)
    print('| 场景 | 推荐 | 理由 |')
    print('|---|---|---|')
    for tag in ['gsm8k', 'lowacc', 'long4k_v2']:
        arms = {k[1]: v for k, v in data.items() if k[0] == tag}
        base = arms.get('baseline')
        if not base or 'dspark' not in arms or 'eagle3' not in arms:
            continue
        dsp = arms['dspark']['output_throughput'] / base['output_throughput']
        eag = arms['eagle3']['output_throughput'] / base['output_throughput']
        name = LOAD_INFO[tag][0]
        best = 'DSpark K=7'
        if eag > dsp:
            best = 'Eagle3 K=7'
        print('| %s | %s（%.3f×）| Eagle3 %.3f×；接受率决定是否值得开投机 |' % (
            name, best, max(dsp, eag), eag))


if __name__ == '__main__':
    main()
