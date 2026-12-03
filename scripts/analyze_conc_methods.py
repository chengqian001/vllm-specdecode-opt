#!/usr/bin/env python3
"""完整并发矩阵: 方法 × 并发 (含基线)"""
import json
import glob


def latest(pat, min_c=1):
    fs = sorted(glob.glob(pat))
    if not fs:
        return None
    with open(fs[-1]) as f:
        d = json.load(f)
    return d if d.get('completed', 0) >= min_c else None


def get(c, method):
    """method: base/dspark/dflash/eagle3"""
    if c == 1:
        if method == 'base':
            return latest('/root/results/baseline/*093318*.json', 200)
        if method == 'dspark':
            return latest('/root/results/dspark_kscan_byK/dspark_K7.json', 200)
        if method == 'dflash':
            return latest('/root/results/methods/dflash_asdspark/*.json', 200)
        if method == 'eagle3':
            return latest('/root/results/methods/eagle3/*.json', 200)
    else:
        if method == 'base':
            return latest('/root/results/conc/c%d_base/*.json' % c, 200)
        if method == 'dspark':
            # DSpark 固定 K=7 在并发目录里叫 "off" (与置信度调度 on 对照)
            return latest('/root/results/conc/c%d/off/*.json' % c, 200)
        return latest('/root/results/conc/c%d_%s/*.json' % (c, method), 200)
    return None


METHODS = ['base', 'dspark', 'dflash', 'eagle3']
LABEL = {'base': '基线(无投机)', 'dspark': 'DSpark', 'dflash': 'DFlash', 'eagle3': 'Eagle3'}


def main():
    print('=' * 96)
    print('完整并发矩阵: 方法 × 并发   (gsm8k_high / 200 prompts / output-len 256 / K=7)')
    print('=' * 96)

    for c in [1, 16, 64]:
        base = get(c, 'base')
        print()
        print('─' * 96)
        print('并发 c=%d    基线吞吐 %s tok/s' % (
            c, ('%.2f' % base['output_throughput']) if base else '—'))
        print('─' * 96)
        print('%-14s %12s %10s %10s %10s %11s %10s' % (
            '方法', '吞吐tok/s', '加速比', 'TTFT', 'TPOT', '接受长度', '接受率%'))
        for m in METHODS:
            d = get(c, m)
            if not d:
                print('%-14s (无数据)' % LABEL[m])
                continue
            sp = (d['output_throughput'] / base['output_throughput']) if base else 0
            al = d.get('spec_decode_acceptance_length')
            ar = d.get('spec_decode_acceptance_rate')
            print('%-14s %12.2f %9.3fx %10.2f %10.3f %11s %10s' % (
                LABEL[m], d['output_throughput'], sp, d['mean_ttft_ms'], d['mean_tpot_ms'],
                ('%.3f' % al) if al else '—', ('%.1f' % ar) if ar else '—'))

    # 跨并发比较
    print()
    print('=' * 96)
    print('【加速比随并发变化】')
    print('=' * 96)
    print('%-14s %12s %12s %12s' % ('方法', 'c=1', 'c=16', 'c=64'))
    for m in METHODS:
        if m == 'base':
            continue
        cells = []
        for c in [1, 16, 64]:
            b = get(c, 'base')
            d = get(c, m)
            cells.append('%11.3fx' % (d['output_throughput'] / b['output_throughput'])
                         if (b and d) else '%12s' % '—')
        print('%-14s %s' % (LABEL[m], ' '.join(cells)))

    # 结论
    print()
    print('=' * 96)
    print('【结论】')
    print('=' * 96)
    for c in [1, 16, 64]:
        b = get(c, 'base')
        if not b:
            continue
        row = []
        for m in ['dspark', 'dflash', 'eagle3']:
            d = get(c, m)
            if d:
                row.append('%s %.3fx' % (LABEL[m], d['output_throughput'] / b['output_throughput']))
        best = max(['dspark', 'dflash', 'eagle3'],
                   key=lambda m: (get(c, m) or {}).get('output_throughput', 0),
                   default=None)
        print('  c=%-3d %s   → 最优: %s' % (c, ' | '.join(row), LABEL[best] if best else '—'))


if __name__ == '__main__':
    main()
