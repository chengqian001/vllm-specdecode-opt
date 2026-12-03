#!/usr/bin/env python3
"""加性成本模型验证：T_step(K) = bias + c1*(K+1)

用法: python3 model_check.py
从 /root/results/dspark_kscan/*.json (K扫描) + /root/results/dspark/*.json (K=11)
"""
import json
import glob
import os

BASE_TPOT = 11.21851872422221
BASE_TPOT_REAL = 88.78506575012543  # 基线吞吐


def acc_len_from_curve(p, k):
    a, s = 1.0, 0.0
    for i in range(min(k, len(p))):
        a *= p[i]
        s += a
    return 1.0 + s


def load():
    pts = {}
    for f in sorted(glob.glob('/root/results/dspark_kscan/*.json')):
        d = json.load(open(f))
        k = infer_k(f, d)
        if k is None:
            continue
        pts[k] = d
    for f in glob.glob('/root/results/dspark/*.json'):
        d = json.load(open(f))
        pts[11] = d
    return pts


def infer_k(path, d):
    import re
    # 从 server 日志名或 JSON 里找；这里先尝试 JSON 字段
    if d.get('spec_decode_num_speculative_tokens'):
        return int(d['spec_decode_num_speculative_tokens'])
    # 从文件名时间戳对照 /root/logs/serve_kscan_K*.log 的 accept 数据反推
    return None


def main():
    pts = load()
    # K 扫描结果文件名不带 K，改用 server 日志推断：
    # bench_kscan_K{K}.log 的 benchmark_duration 与结果文件时间戳一一对应
    ks = infer_k_from_logs()
    for k, f in ks.items():
        if k not in pts and os.path.exists(f):
            pts[k] = json.load(open(f))

    print("=" * 76)
    print("加性成本模型验证   T_step(K) = bias + c1 * (K+1)")
    print("=" * 76)
    print()

    rows = []
    for k in sorted(pts):
        d = pts[k]
        A = d.get('spec_decode_acceptance_length')
        tpot = d.get('mean_tpot_ms')
        if not A or not tpot:
            continue
        rows.append((k, A, tpot, tpot * A, d))

    if len(rows) < 2:
        print("数据点不足")
        return

    print("%-6s %-10s %-12s %-14s %-12s %s" % ("K", "A(K)", "TPOT(ms)", "T_step(ms)", "吞吐", "加速比"))
    for k, A, tpot, T, d in rows:
        print("%-6d %-10.4f %-12.4f %-14.4f %-12.2f %.3fx" % (
            k, A, tpot, T, d['output_throughput'], d['output_throughput'] / BASE_TPOT_REAL))

    # 两点解
    (k1, A1, t1, T1, d1), (k2, A2, t2, T2, d2) = rows[0], rows[-1]
    if k2 == k1:
        return
    c1 = (T2 - T1) / ((k2 + 1) - (k1 + 1))
    bias = T1 - c1 * (k1 + 1)
    print()
    print("两点解: c1 = %.5f ms/token,  bias = %.5f ms" % (c1, bias))

    if len(rows) >= 3:
        # 最小二乘
        import numpy as np
        Ks = np.array([r[0] for r in rows], float)
        As = np.array([r[1] for r in rows], float)
        Ts = np.array([r[3] for r in rows], float)
        M = np.stack([np.ones_like(Ks), Ks + 1], axis=1)
        coef, *_ = np.linalg.lstsq(M, Ts, rcond=None)
        resid = Ts - M @ coef
        print("最小二乘(%d点): bias = %.5f ms, c1 = %.5f ms/token, RMSE = %.5f ms, R² = %.5f" % (
            len(rows), coef[0], coef[1], np.sqrt(np.mean(resid ** 2)),
            1 - np.var(resid) / np.var(Ts) if np.var(Ts) > 0 else 1.0))
        bias, c1 = coef[0], coef[1]

    print()
    print("=" * 76)
    print("模型预测 vs 实测（对账）")
    print("=" * 76)
    print("%-6s %-12s %-14s %-14s %-12s %s" % ("K", "A(K)", "预测TPOT", "实测TPOT", "偏差", "预测吞吐"))
    for k, A, tpot, T, d in rows:
        pred_T = bias + c1 * (k + 1)
        pred_tpot = pred_T / A
        err = 100 * (pred_tpot - tpot) / tpot
        print("%-6d %-12.4f %-14.4f %-14.4f %+11.2f%% %-12.1f" % (
            k, A, pred_tpot, tpot, err, 1000 / pred_tpot))

    # 预测未实测的 K
    measured = {r[0] for r in rows}
    print()
    print("未实测 K 的模型外推（用 K=11 的逐位接受率曲线推 A(K)）:")
    p11 = None
    for k, A, tpot, T, d in rows:
        if k == 11:
            p11 = d.get('spec_decode_per_position_acceptance_rates')
    if p11:
        for k in [2, 3, 5, 7]:
            if k in measured:
                continue
            A = acc_len_from_curve(p11, k)
            pred_T = bias + c1 * (k + 1)
            pred_tpot = pred_T / A
            print("  K=%-3d A(K)=%.4f → 预测 TPOT %.4f ms, 预测吞吐 %.1f tok/s (%.3fx)" % (
                k, A, pred_tpot, 1000 / pred_tpot, 1000 / pred_tpot / BASE_TPOT_REAL))


def infer_k_from_logs():
    """通过 bench_kscan_K{K}.log 的结束时间 → 结果文件时间戳 匹配"""
    out = {}
    bench_logs = sorted(glob.glob('/root/logs/bench_kscan_K*.log'))
    results = sorted(glob.glob('/root/results/dspark_kscan/*.json'))
    if not bench_logs or not results:
        return out
    # 结果文件名带时间戳 YYYYMMDD-HHMMSS
    import re
    for bl in bench_logs:
        m = re.search(r'_K(\d+)\.log', bl)
        if not m:
            continue
        k = int(m.group(1))
        # 取该 bench 日志的结束时间（取文件 mtime 近似）
        end_ts = os.path.getmtime(bl)
        best, bestdiff = None, 1e18
        for r in results:
            mm = re.search(r'-(\d{8})-(\d{6})\.json', r)
            if not mm:
                continue
            t = mm.group(1) + mm.group(2)
            import datetime
            ts = datetime.datetime.strptime(t, '%Y%m%d%H%M%S').timestamp()
            diff = abs(ts - end_ts)
            if diff < bestdiff:
                best, bestdiff = r, diff
        if best and bestdiff < 600:
            out[k] = best
    return out


if __name__ == '__main__':
    main()
