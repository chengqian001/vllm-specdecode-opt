#!/usr/bin/env python3
"""置信度调度（#47808）三臂对比分析

三臂设计:
  off        : 固定 K=7, draft backend = FLASH_ATTN (FA2)      ← 原基线配置
  off_triton : 固定 K=7, draft backend = TRITON_ATTN            ← 隔离 backend 差异
  on         : enable_adaptive_verification=true, TRITON_ATTN   ← 置信度调度

归因链:
  调度净收益 = (on 吞吐 - off_triton 吞吐) / off_triton 吞吐
  backend 差异 = (off_triton - off) / off
  → 只有把 off_triton 作为对照, 才能把 backend 影响从调度收益里剥离

同时对比 draft token 数 (每轮实际验证多少), 这是置信度调度的直接体现。
"""
import json
import glob
import os

BASE_TPOT = 11.21851872422221
BASE_THROUGHPUT = 88.78506575012543
BASE_TTFT = 22.302672549849376


def latest(pattern):
    fs = sorted(glob.glob(pattern))
    if not fs:
        return None
    with open(fs[-1]) as f:
        d = json.load(f)
    return d if d.get('completed') == 200 else None


def collect():
    out = {}
    for tag, label, backend, sched in [
        ('off', '固定 K=7 · FLASH_ATTN', 'FLASH_ATTN (FA2)', '关'),
        ('off_triton', '固定 K=7 · TRITON_ATTN', 'TRITON_ATTN', '关'),
        ('on', '置信度调度 · TRITON_ATTN', 'TRITON_ATTN', '开'),
    ]:
        d = latest('/root/results/conf_sched/%s/*.json' % tag)
        if d:
            out[tag] = (label, backend, sched, d)
    return out


def main():
    arms = collect()
    if not arms:
        print('无可用结果')
        return

    print('=' * 96)
    print('置信度调度（#47808 enable_adaptive_verification）三臂对比')
    print('=' * 96)
    print()

    hdr = ('%-26s %11s %9s %9s %10s %9s %10s %11s' % (
        '臂', '吞吐tok/s', '加速比', 'TTFT', 'TPOT', 'ITL', '接受长度', '每轮draft'))
    print(hdr)
    print('-' * 96)

    rows = {}
    for tag in ['off', 'off_triton', 'on']:
        if tag not in arms:
            print('%-26s (无数据)' % tag)
            continue
        label, backend, sched, d = arms[tag]
        thr = d['output_throughput']
        al = d.get('spec_decode_acceptance_length')
        nd = d.get('spec_decode_num_drafts')
        dt = d.get('spec_decode_draft_tokens')
        per_draft = ('%.2f' % (dt / nd)) if (nd and dt) else '—'
        print('%-26s %11.2f %8.3fx %9.2f %10.3f %9.2f %10s %11s' % (
            label, thr, thr / BASE_THROUGHPUT, d['mean_ttft_ms'], d['mean_tpot_ms'],
            d.get('mean_itl_ms', 0),
            ('%.3f' % al) if al else '—', per_draft))
        rows[tag] = d

    print()
    print('-' * 96)
    print('归因分解')
    print('-' * 96)
    if 'off' in rows and 'off_triton' in rows:
        a, b = rows['off'], rows['off_triton']
        be = (b['output_throughput'] - a['output_throughput']) / a['output_throughput']
        print('① backend 差异 (FA2 → TRITON, 调度均关): %+.2f%%  (%.2f → %.2f tok/s)' % (
            be * 100, a['output_throughput'], b['output_throughput']))
    if 'off_triton' in rows and 'on' in rows:
        a, b = rows['off_triton'], rows['on']
        sc = (b['output_throughput'] - a['output_throughput']) / a['output_throughput']
        print('② 置信度调度净收益 (同 TRITON backend):     %+.2f%%  (%.2f → %.2f tok/s)' % (
            sc * 100, a['output_throughput'], b['output_throughput']))
    if 'off' in rows and 'on' in rows:
        a, b = rows['off'], rows['on']
        tot = (b['output_throughput'] - a['output_throughput']) / a['output_throughput']
        print('③ 合计 (原始基线 vs 调度开):                 %+.2f%%' % (tot * 100))

    print()
    print('-' * 96)
    print('机制: 每轮实际验证的 draft token 数（置信度调度的直接体现）')
    print('-' * 96)
    for tag in ['off', 'off_triton', 'on']:
        if tag not in rows:
            continue
        d = rows[tag]
        nd = d.get('spec_decode_num_drafts')
        dt = d.get('spec_decode_draft_tokens')
        at = d.get('spec_decode_accepted_tokens')
        if nd and dt:
            print('  %-12s 每轮 draft %5.2f 个 → 每轮接受 %5.2f 个  (draft 浪费率 %5.1f%%)' % (
                tag, dt / nd, at / nd, 100 * (dt - at) / dt))

    print()
    print('-' * 96)
    print('服务侧指标（TPOT vs ITL 的 trade-off）')
    print('-' * 96)
    for tag in ['off', 'off_triton', 'on']:
        if tag not in rows:
            continue
        d = rows[tag]
        print('  %-12s TTFT %6.2f  TPOT %6.3f  ITL %6.2f   (基线 TTFT %.2f / TPOT %.3f / ITL %.2f)' % (
            tag, d['mean_ttft_ms'], d['mean_tpot_ms'], d.get('mean_itl_ms', 0),
            BASE_TTFT, BASE_TPOT, 11.1747))


if __name__ == '__main__':
    main()
