#!/usr/bin/env python3
"""并发维度分析: c=1 / 16 / 64 × 置信度调度 off/on

核心问题: #47808 的 claim —— fixed-K 在高并发区会崩溃, 置信度调度能救
对照设计: 每档内 off/on 两臂, 全部 200 prompts, 同一 draft backend (TRITON_ATTN)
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


def main():
    print('=' * 100)
    print('并发维度: 置信度调度 off/on  (K=7 / gsm8k_high / 200 prompts / output-len 256)')
    print('=' * 100)

    rows = []
    for c in [1, 16, 64]:
        if c == 1:
            off = latest('/root/results/conf_sched/off/*.json', 200)
            on = latest('/root/results/conf_sched/on/*.json', 200)
        else:
            off = latest('/root/results/conc/c%d/off/*.json' % c, 200)
            on = latest('/root/results/conc/c%d/on/*.json' % c, 200)
        rows.append((c, off, on))

    print()
    print('%-6s %-6s %12s %10s %9s %9s %10s %11s' % (
        '并发', '调度', '吞吐tok/s', 'TTFT', 'TPOT', 'ITL', '接受长度', '每轮draft'))
    print('-' * 100)
    for c, off, on in rows:
        for tag, d in [('off', off), ('on', on)]:
            if not d:
                print('%-6d %-6s (无数据)' % (c, tag))
                continue
            nd = d.get('spec_decode_num_drafts')
            dt = d.get('spec_decode_draft_tokens')
            pd = ('%.2f' % (dt / nd)) if (nd and dt) else '—'
            print('%-6d %-6s %12.2f %10.2f %9.3f %9.2f %10.3f %11s' % (
                c, tag, d['output_throughput'], d['mean_ttft_ms'], d['mean_tpot_ms'],
                d.get('mean_itl_ms', 0), d.get('spec_decode_acceptance_length', 0), pd))

    print()
    print('-' * 100)
    print('★ 置信度调度净收益 vs 并发')
    print('-' * 100)
    print('%-8s %14s %14s %14s' % ('并发', 'off (tok/s)', 'on (tok/s)', '净收益'))
    for c, off, on in rows:
        if not (off and on):
            print('%-8d (数据不全)' % c)
            continue
        gain = (on['output_throughput'] / off['output_throughput'] - 1) * 100
        print('%-8d %14.2f %14.2f %+13.2f%%' % (
            c, off['output_throughput'], on['output_throughput'], gain))

    # 固定 K 在高并发下是否"崩溃"
    print()
    print('-' * 100)
    print('★ fixed-K 在高并发下是否崩溃（相对 c=1 的单位请求效率）')
    print('-' * 100)
    base = next((off for c, off, on in rows if c == 1 and off), None)
    if base:
        print('%-8s %14s %14s %14s' % ('并发', '总吞吐倍数', '每请求吞吐倍数', '接受长度'))
        for c, off, on in rows:
            if not off:
                continue
            tot = off['output_throughput'] / base['output_throughput']
            per = tot / c
            print('%-8d %14.2f %14.3f %14.3f' % (
                c, tot, per, off.get('spec_decode_acceptance_length', 0)))
        print()
        print('  → 若"每请求吞吐倍数"随并发上升, 说明 fixed-K 在高并发下并未崩溃')
        print('    (GPU 批处理效率提升 > 验证步变长的代价)')


if __name__ == '__main__':
    main()
