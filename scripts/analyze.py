#!/usr/bin/env python3
"""投机解码评测结果分析器 —— break-even 成本模型对账

用法:
  python analyze.py <results_dir> [--out report.json]

设计要点:
1. 控制变量校验: 各臂的 total_input_tokens / total_output_tokens 必须一致，否则拒绝出结论
2. 加性成本模型 (对齐 SGLang T=bias+alpha(bs)+theta(K) 形式):
       T_step(K) = bias + alpha(bs) + theta(M),  M = K+1
       TPOT(K)   = T_step(K) / A(K)
   其中 A(K) = 期望接受长度, 由逐位接受率 p_i 的累积乘积给出
3. 对账: 用部分 K 点拟合模型, 在留出的 K 点上做预测, 报告偏差
"""
import json
import glob
import os
import sys
import argparse


def load_results(results_dir):
    """加载一个目录下所有 bench JSON, 按 (method, K) 归一化"""
    arms = {}
    for path in sorted(glob.glob(os.path.join(results_dir, "**", "*.json"), recursive=True)):
        with open(path, "r", encoding="utf-8") as f:
            d = json.load(f)
        if not d.get("completed"):
            continue

        # 从路径推断 arm 名: results/<arm>/<file>.json
        rel = os.path.relpath(path, results_dir)
        parts = rel.split(os.sep)
        arm = parts[0] if len(parts) > 1 else "unknown"

        k = None
        # 文件名里带 K 时解析 (如 ..._K5_... 或 由此推断)
        for token in parts[-1].replace("-", "_").split("_"):
            if token.startswith("K") and token[1:].isdigit():
                k = int(token[1:])
        if k is None:
            k = d.get("spec_decode_num_speculative_tokens")

        arms.setdefault(arm, {"files": [], "K": k, "data": d})
        arms[arm]["files"].append(path)
        arms[arm]["data"] = d
        arms[arm]["K"] = k
    return arms


def expected_acceptance(per_pos, k):
    """由逐位接受率 p_i 算期望接受长度 A(K) = 1 + sum_{i<K} prod_{j<=i} p_j

    (bonus token 恒被接受，故至少 1)
    """
    if not per_pos:
        return 1.0
    acc = 1.0
    total = 0.0
    for i in range(min(k, len(per_pos))):
        acc *= per_pos[i]
        total += acc
    return 1.0 + total


def check_control(arms):
    """控制变量校验: input/output tokens 必须一致"""
    issues = []
    toks = {}
    for name, a in arms.items():
        d = a["data"]
        toks[name] = (d.get("total_input_tokens"), d.get("total_output_tokens"))
    uniq = set(toks.values())
    if len(uniq) > 1:
        issues.append(f"控制变量不一致: {toks}")
    return issues, toks


def fit_additive_model(points):
    """拟合 T_step(K) = bias + c1 * (K+1)

    points: [(K, A(K), T_step_obs)]
    最少 2 点解 2 参数, >=3 点做最小二乘
    """
    import numpy as np

    Ks = np.array([p[0] for p in points], dtype=float)
    As = np.array([p[1] for p in points], dtype=float)
    Ts = np.array([p[2] for p in points], dtype=float)  # T_step = TPOT * A

    if len(points) < 2:
        return None

    if len(points) == 2:
        # 精确解: bias + c1*(K+1) = T
        M = np.stack([np.ones_like(Ks), Ks + 1], axis=1)
        coef, *_ = np.linalg.lstsq(M, Ts, rcond=None)
        return {"bias": float(coef[0]), "c1": float(coef[1]), "n": len(points),
                "resid": float(np.sqrt(np.mean((M @ coef - Ts) ** 2)))}

    # 最小二乘, 带残差
    M = np.stack([np.ones_like(Ks), Ks + 1], axis=1)
    coef, *_ = np.linalg.lstsq(M, Ts, rcond=None)
    resid = Ts - M @ coef
    return {"bias": float(coef[0]), "c1": float(coef[1]), "n": len(points),
            "resid": float(np.sqrt(np.mean(resid ** 2))),
            "resid_max": float(np.max(np.abs(resid))),
            "r2": float(1 - np.var(resid) / np.var(Ts)) if np.var(Ts) > 0 else 1.0}


def predict(model, k, acc_len):
    T = model["bias"] + model["c1"] * (k + 1)
    return T / acc_len


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results_dir")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    arms = load_results(args.results_dir)
    if not arms:
        print("没有可用结果")
        return

    issues, toks = check_control(arms)

    print("=" * 78)
    print("投机解码评测结果汇总")
    print("=" * 78)
    print(f"\n控制变量校验: {'通过 (各臂 token 数一致)' if not issues else '不通过!'}")
    for n, t in toks.items():
        print(f"  {n:28s} input={t[0]} output={t[1]}")
    for i in issues:
        print(f"  [!] {i}")

    # 找基线
    base = None
    for name, a in arms.items():
        if not a["data"].get("spec_decode_acceptance_length"):
            base = a
            break

    rows = []
    print("\n" + "-" * 78)
    hdr = f"{'arm':<22}{'K':>4}{'out tok/s':>12}{'speedup':>10}{'TTFT ms':>10}{'TPOT ms':>10}{'ITL ms':>9}{'acc len':>9}{'acc %':>8}"
    print(hdr)
    print("-" * 78)
    for name, a in sorted(arms.items(), key=lambda kv: (kv[1]["K"] is None, kv[1]["K"])):
        d = a["data"]
        K = a["K"]
        otp = d.get("output_throughput", 0)
        sp = (otp / base["data"]["output_throughput"]) if base else 0
        al = d.get("spec_decode_acceptance_length")
        ar = d.get("spec_decode_acceptance_rate")
        rows.append({
            "arm": name, "K": K,
            "output_throughput": otp,
            "speedup": sp,
            "mean_ttft_ms": d.get("mean_ttft_ms"),
            "mean_tpot_ms": d.get("mean_tpot_ms"),
            "mean_itl_ms": d.get("mean_itl_ms"),
            "acceptance_length": al,
            "acceptance_rate": ar,
            "per_position_acceptance_rates": d.get("spec_decode_per_position_acceptance_rates"),
            "num_drafts": d.get("spec_decode_num_drafts"),
            "draft_tokens": d.get("spec_decode_draft_tokens"),
            "accepted_tokens": d.get("spec_decode_accepted_tokens"),
        })
        print(f"{name:<22}{(K if K is not None else '-'):>4}{otp:>12.2f}{sp:>10.3f}"
              f"{d.get('mean_ttft_ms', 0):>10.2f}{d.get('mean_tpot_ms', 0):>10.3f}"
              f"{d.get('mean_itl_ms', 0):>9.2f}"
              f"{(f'{al:.3f}' if al else '-'):>9}{(f'{ar:.1f}' if ar else '-'):>8}")

    # draft 浪费分析
    print("\n" + "-" * 78)
    print("draft token 浪费分析 (每轮 draft 数 vs 每轮接受数)")
    print("-" * 78)
    for r in rows:
        if r["num_drafts"] and r["draft_tokens"]:
            per_draft = r["draft_tokens"] / r["num_drafts"]
            per_acc = r["accepted_tokens"] / r["num_drafts"]
            waste = 100 * (r["draft_tokens"] - r["accepted_tokens"]) / r["draft_tokens"]
            print(f"  {r['arm']:<22} K={r['K']}  每轮 draft {per_draft:5.2f} → 接受 {per_acc:5.2f}  浪费 {waste:5.1f}%")

    # 模型拟合
    print("\n" + "-" * 78)
    print("break-even 加性成本模型对账  T_step(K) = bias + c1*(K+1)")
    print("-" * 78)
    pts = []
    for r in rows:
        if r["K"] and r["acceptance_length"] and r["mean_tpot_ms"]:
            per_pos = r["per_position_acceptance_rates"]
            A = expected_acceptance(per_pos, r["K"]) if per_pos else r["acceptance_length"]
            T = r["mean_tpot_ms"] * A
            pts.append((r["K"], A, T, r))
    if len(pts) >= 2:
        pts.sort()
        print("\n  实测 T_step = TPOT * A(K):")
        for K, A, T, r in pts:
            print(f"    K={K:<3} A(K)={A:.3f}  T_step={T:7.4f} ms   (实测 TPOT {r['mean_tpot_ms']:.3f} ms, 吞吐 {r['output_throughput']:.1f} tok/s)")

        model = fit_additive_model([(p[0], p[1], p[2]) for p in pts])
        print(f"\n  拟合结果: bias={model['bias']:.4f} ms, c1={model['c1']:.4f} ms/token, "
              f"n={model['n']}, RMSE={model.get('resid', 0):.4f} ms")
        if "r2" in model:
            print(f"  R² = {model['r2']:.4f}   (最大残差 {model['resid_max']:.4f} ms)")

        # 留一验证: 用部分点拟合, 预测留出的点
        if len(pts) >= 3:
            print("\n  留一交叉验证 (预测 → 实测 → 偏差):")
            for i in range(len(pts)):
                train = [p for j, p in enumerate(pts) if j != i]
                m = fit_additive_model([(p[0], p[1], p[2]) for p in train])
                K, A, T, r = pts[i]
                pred_tpot = predict(m, K, A)
                actual = r["mean_tpot_ms"]
                err = 100 * (pred_tpot - actual) / actual
                print(f"    K={K:<3} 预测 TPOT {pred_tpot:6.3f} ms  实测 {actual:6.3f} ms  偏差 {err:+6.2f}%")

        rows_out = {"arms": rows, "model": model if model else None}
        if args.out:
            with open(args.out, "w", encoding="utf-8") as f:
                json.dump(rows_out, f, indent=2, ensure_ascii=False)
            print(f"\n  已写出 {args.out}")
    else:
        print(f"\n  需要 >=2 个带 K 的 arm 才能拟合, 当前 {len(pts)} 个")

    print()


if __name__ == "__main__":
    main()
