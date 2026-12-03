#!/usr/bin/env python3
"""break-even 加性成本模型: 样本外验证 (真正的预测能力检验)

方法:
  1. 用前 N-1 个 K 点拟合 T_step(K) = bias + c1*(K+1)
  2. 在留出的 K 点上预测 TPOT
  3. 报告偏差
同时输出逐位接受率曲线随 K 的变化 (模型待修正点 #1)
"""
import json
import glob
import os
import re

BASE_TPOT = 11.21851872422221
BASE_TPOT_REAL = 88.78506575012543


def load_kscan():
    """从归档目录读 dspark_K*.json"""
    out = {}
    for f in glob.glob('/root/results/dspark_kscan_byK/dspark_K*.json'):
        m = re.search(r'_K(\d+)\.json', f)
        if not m:
            continue
        k = int(m.group(1))
        out[k] = json.load(open(f))
    # K=11 单独那臂
    for f in glob.glob('/root/results/dspark/*.json'):
        d = json.load(open(f))
        if d.get('completed') == 200:
            out[11] = d
    return out


def acc_len_from_curve(p, k):
    a, s = 1.0, 0.0
    for i in range(min(k, len(p))):
        a *= p[i]
        s += a
    return 1.0 + s


def main():
    pts = load_kscan()
    print("=" * 78)
    print("break-even 加性成本模型 —— 样本外验证")
    print("=" * 78)
    print()

    rows = []
    for k in sorted(pts):
        d = pts[k]
        A = d.get('spec_decode_acceptance_length')
        tpot = d.get('mean_tpot_ms')
        if not A or not tpot:
            continue
        rows.append({
            'K': k, 'A': A, 'tpot': tpot, 'T': tpot * A, 'd': d,
            'p': d.get('spec_decode_per_position_acceptance_rates', []),
        })

    print("实测数据:")
    print("%-6s %-10s %-12s %-14s %-12s %-9s %s" % (
        "K", "A(K)", "TPOT(ms)", "T_step(ms)", "吞吐", "加速比", "每轮draft→接受"))
    for r in rows:
        d = r['d']
        nd = d.get('spec_decode_num_drafts')
        dt = d.get('spec_decode_draft_tokens')
        at = d.get('spec_decode_accepted_tokens')
        waste = ""
        if nd and dt and at:
            waste = "%.2f→%.2f" % (dt / nd, at / nd)
        print("%-6d %-10.4f %-12.4f %-14.4f %-12.2f %-9.3f %s" % (
            r['K'], r['A'], r['tpot'], r['T'], d['output_throughput'],
            d['output_throughput'] / BASE_TPOT_REAL, waste))

    if len(rows) < 3:
        print("\n数据点不足 3 个，无法做样本外验证")
        return

    # 全量最小二乘
    import numpy as np
    Ks = np.array([r['K'] for r in rows], float)
    Ts = np.array([r['T'] for r in rows], float)
    M = np.stack([np.ones_like(Ks), Ks + 1], axis=1)
    coef, *_ = np.linalg.lstsq(M, Ts, rcond=None)
    resid = Ts - M @ coef
    bias, c1 = coef
    print()
    print("全量拟合 (%d 点):  T_step = %.5f + %.5f*(K+1)   RMSE=%.5f ms  R²=%.5f" % (
        len(rows), bias, c1, np.sqrt(np.mean(resid ** 2)),
        1 - np.var(resid) / np.var(Ts) if np.var(Ts) > 0 else 1.0))

    # ★ 样本外验证: 留一法
    print()
    print("=" * 78)
    print("★ 留一交叉验证（样本外预测，不用该点的数据）")
    print("=" * 78)
    print("%-6s %-14s %-14s %-12s %s" % ("K", "预测TPOT", "实测TPOT", "偏差", "预测吞吐"))
    errs = []
    for i in range(len(rows)):
        tr = [rows[j] for j in range(len(rows)) if j != i]
        Kt = np.array([r['K'] for r in tr], float)
        Tt = np.array([r['T'] for r in tr], float)
        Mt = np.stack([np.ones_like(Kt), Kt + 1], axis=1)
        ct, *_ = np.linalg.lstsq(Mt, Tt, rcond=None)
        r = rows[i]
        pred_tpot = (ct[0] + ct[1] * (r['K'] + 1)) / r['A']
        err = 100 * (pred_tpot - r['tpot']) / r['tpot']
        errs.append(abs(err))
        print("%-6d %-14.4f %-14.4f %+11.2f%% %-12.1f" % (
            r['K'], pred_tpot, r['tpot'], err, 1000 / pred_tpot))
    print("\n平均绝对偏差: %.2f%%   最大偏差: %.2f%%" % (sum(errs) / len(errs), max(errs)))

    # 接受率曲线随 K 的变化 —— 模型待修正点 #1
    print()
    print("=" * 78)
    print("★ 接受率曲线随 K 的变化（模型待修正点 #1）")
    print("=" * 78)
    for r in rows:
        p = r['p']
        if p:
            print("  K=%-3d p0=%.4f  A=%.4f  (p0 从 K=1 的 %.4f → K=11 的 %.4f)" % (
                r['K'], p[0], r['A'],
                next((x['p'][0] for x in rows if x['K'] == 1 and x['p']), 0),
                next((x['p'][0] for x in rows if x['K'] == 11 and x['p']), 0)))
    print("  → 若 p0 随 K 变化，说明 A(K) 不能简单从 K=11 的曲线截断得到")

    # 外推未测 K
    measured = {r['K'] for r in rows}
    p11 = next((r['p'] for r in rows if r['K'] == 11 and r['p']), None)
    if p11:
        print()
        print("未实测 K 的外推（用 K=11 曲线截断推 A(K)，会因 p0 漂移而偏高）:")
        for k in [2, 3, 5, 7, 9]:
            if k in measured:
                continue
            A = acc_len_from_curve(p11, k)
            pred_tpot = (bias + c1 * (k + 1)) / A
            print("  K=%-3d A(K)=%.4f → 预测 TPOT %.4f ms, 吞吐 %.1f tok/s (%.3fx)" % (
                k, A, pred_tpot, 1000 / pred_tpot, 1000 / pred_tpot / BASE_TPOT_REAL))

    # 纯线性对照模型 (bias=0) —— 检验 bias 项是否真的需要
    print()
    print("=" * 78)
    print("模型形式对比：加性 (bias + c1*(K+1)) vs 纯线性 (c1*(K+1))")
    print("=" * 78)
    c1_lin = (Ts @ Ks) / (Ks @ Ks + Ks.sum())
    # 注意纯线性不含 +1，用 (K) 而不是 (K+1)
    Ml = np.stack([Ks], axis=1)
    cl, *_ = np.linalg.lstsq(Ml, Ts, rcond=None)
    resid_l = Ts - Ml @ cl
    print("  加性   T = %.5f + %.5f*(K+1):  RMSE=%.5f ms  R²=%.5f" % (
        bias, c1, np.sqrt(np.mean(resid ** 2)), 1 - np.var(resid) / np.var(Ts)))
    print("  纯线性 T = %.5f*K:              RMSE=%.5f ms  R²=%.5f" % (
        cl[0], np.sqrt(np.mean(resid_l ** 2)), 1 - np.var(resid_l) / np.var(Ts)))
    print("  → bias 项占 T_step 的 %.1f%%（纯固定开销，与 K 无关）" % (100 * bias / Ts.mean()))


if __name__ == '__main__':
    main()
