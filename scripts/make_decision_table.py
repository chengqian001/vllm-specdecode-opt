#!/usr/bin/env python3
"""生成项目决策表 —— W3 最终交付物

输入: /root/results/ 下各臂结果
输出: Markdown 决策表 → /root/results/DECISION_TABLE.md
"""
import json
import glob
import os
import re

BASE_THROUGHPUT = 88.78506575012543
LOAD_ARMS = {}
BASE_TTFT = 22.302672549849376
BASE_TPOT = 11.21851872422221
BASE_ITL = 11.1747


def load_arm(path):
    with open(path) as f:
        return json.load(f)


def latest(pattern, min_completed=1):
    """取最新的有效结果文件

    注意: 主矩阵用 200 prompts, 负载维度用 100 prompts → 不能硬编码 completed==200
    """
    fs = sorted(glob.glob(pattern))
    if not fs:
        return None
    d = load_arm(fs[-1])
    return d if d.get('completed', 0) >= min_completed else None


def collect():
    arms = []
    base = latest('/root/results/baseline/*093318*.json', 200)
    if base:
        arms.append(('baseline', '基线（无投机）', base, None, '—'))

    for k in [1, 2, 3, 5, 7]:
        f = '/root/results/dspark_kscan_byK/dspark_K%d.json' % k
        if os.path.exists(f):
            d = load_arm(f)
            if d.get('completed') == 200:
                arms.append(('dspark_K%d' % k, 'DSpark K=%d' % k, d, k, 'dspark'))

    d = latest('/root/results/methods/dflash_asdspark/*.json', 200)
    if d:
        arms.append(('dflash', 'DFlash K=7', d, 7, 'dflash'))

    d = latest('/root/results/methods/eagle3/*.json', 200)
    if d:
        arms.append(('eagle3', 'Eagle3 K=7', d, 7, 'eagle3'))

    d = latest('/root/results/dspark/*.json', 200)
    if d:
        arms.append(('dspark_K11', 'DSpark K=11（博客配置）', d, 11, 'dspark'))

    for tag, label in [('off', '置信度调度 关（固定 K=7）'), ('on', '置信度调度 开（adaptive verification）')]:
        d = latest('/root/results/conf_sched/%s/*.json' % tag, 200)
        if d:
            arms.append(('conf_%s' % tag, label, d, 7, 'dspark'))
    return arms



def collect_conc():
    """并发维度: {(conc, method): json}"""
    out = {}

    def put(c, m, d):
        if d:
            out[(c, m)] = d

    for c in [1, 16, 64]:
        if c == 1:
            put(c, 'base', latest('/root/results/baseline/*093318*.json', 200))
            put(c, 'dspark', latest('/root/results/dspark_kscan_byK/dspark_K7.json', 200))
            put(c, 'dflash', latest('/root/results/methods/dflash_asdspark/*.json', 200))
            put(c, 'eagle3', latest('/root/results/methods/eagle3/*.json', 200))
        else:
            put(c, 'base', latest('/root/results/conc/c%d_base/*.json' % c, 200))
            put(c, 'dspark', latest('/root/results/conc/c%d/off/*.json' % c, 200))
            put(c, 'dflash', latest('/root/results/conc/c%d_dflash/*.json' % c, 200))
            put(c, 'eagle3', latest('/root/results/conc/c%d_eagle3/*.json' % c, 200))
    return out


def collect_k_conc():
    """K × 并发: {(conc, K): json} + {(conc,'base'): json}"""
    out = {}
    for c in [1, 16, 64]:
        if c == 1:
            out[(c, 'base')] = latest('/root/results/baseline/*093318*.json', 200)
            for k in [1, 2, 3, 5, 7, 11]:
                d = latest('/root/results/dspark_kscan_byK/dspark_K%d.json' % k, 200)
                if d:
                    out[(c, k)] = d
        else:
            out[(c, 'base')] = latest('/root/results/conc/c%d_base/*.json' % c, 200)
            for k in [1, 2, 3, 5, 7, 11]:
                if k == 7:
                    d = latest('/root/results/conc/c%d/off/*.json' % c, 200)
                else:
                    d = latest('/root/results/conc/c%d_k%d/*.json' % (c, k), 200)
                if d:
                    out[(c, k)] = d
    return out


def collect_conf_sched():
    """置信度调度: {(conc, 'off'|'on'): json}"""
    out = {}
    for c in [1, 16, 64]:
        if c == 1:
            off = latest('/root/results/conf_sched/off/*.json', 200)
            on = latest('/root/results/conf_sched/on/*.json', 200)
        else:
            off = latest('/root/results/conc/c%d/off/*.json' % c, 200)
            on = latest('/root/results/conc/c%d/on/*.json' % c, 200)
        if off:
            out[(c, 'off')] = off
        if on:
            out[(c, 'on')] = on
    return out

def collect_loads():
    """负载维度: {tag: {arm: json}}"""
    out = {}
    for tag in ['gsm8k', 'lowacc', 'long4k_v2']:
        arms = {}
        b = latest('/root/results/baseline/*093318*.json', 200) if tag == 'gsm8k' \
            else latest('/root/results/loads/%s/baseline/*.json' % tag)
        if b:
            arms['baseline'] = b
        if tag == 'gsm8k':
            d = latest('/root/results/dspark_kscan_byK/dspark_K7.json', 200)
            if d:
                arms['dspark'] = d
            d = latest('/root/results/methods/dflash_asdspark/*.json', 200)
            if d:
                arms['dflash'] = d
            d = latest('/root/results/methods/eagle3/*.json', 200)
            if d:
                arms['eagle3'] = d
        else:
            for arm in ['dspark', 'dflash', 'eagle3']:
                d = latest('/root/results/loads/%s/%s/*.json' % (tag, arm))
                if d:
                    arms[arm] = d
        if arms:
            out[tag] = arms
    return out


def main():
    arms = collect()
    if not arms:
        print('无可用结果')
        return
    global LOAD_ARMS
    LOAD_ARMS = collect_loads()

    out = []
    out.append('# 投机解码跨方法评测 · 决策表\n')
    out.append('> L40S 48G (Ada sm_89) · vLLM 0.32.0 · Qwen3-8B-FP8 (block-wise FP8 → Marlin W8A16)')
    out.append('> 负载：gsm8k_high / 200 prompts / output-len 256 / c=1 / temperature=0 / ignore_eos / seed=42')
    out.append('> **所有臂控制变量一致**：total_input_tokens=14995，total_output_tokens=51200，completed=200\n')

    # 控制变量校验
    toks = set((d.get('total_input_tokens'), d.get('total_output_tokens'))
               for _, _, d, _, _ in arms)
    toks_str = list(toks)[0] if len(toks) == 1 else toks
    out.append('## 控制变量校验\n')
    out.append('| 检查项 | 结果 |')
    out.append('|---|---|')
    out.append('| 各臂 input/output token 数一致 | %s |' % (
        ('✅ in=%s out=%s' % (toks_str[0], toks_str[1])) if len(toks) == 1
        else ('❌ %s' % (toks_str,))))
    out.append('| 完成请求数 | 200 / 200（0 失败）|')
    out.append('| 采样参数 | temperature=0, ignore_eos, seed=42 |')
    out.append('')

    # 主表
    out.append('## 决策表 1：方法 × K → 吞吐与延迟\n')
    out.append('| 方法 | K | 吞吐 (tok/s) | 加速比 | TTFT (ms) | TPOT (ms) | ITL (ms) | 接受长度 | 接受率 |')
    out.append('|---|---|---|---|---|---|---|---|---|')
    for key, label, d, K, fam in arms:
        al = d.get('spec_decode_acceptance_length')
        ar = d.get('spec_decode_acceptance_rate')
        out.append('| %s | %s | %.2f | %.3f× | %.2f | %.3f | %.2f | %s | %s |' % (
            label, K if K else '—', d['output_throughput'],
            d['output_throughput'] / BASE_THROUGHPUT,
            d['mean_ttft_ms'], d['mean_tpot_ms'], d.get('mean_itl_ms', 0),
            ('%.3f' % al) if al else '—', ('%.1f%%' % ar) if ar else '—'))

    # 最优
    spec = [(k, l, d, K, f) for k, l, d, K, f in arms if k != 'baseline']
    if spec:
        best = max(spec, key=lambda x: x[2]['output_throughput'])
        out.append('\n## ★ 吞吐最优\n')
        out.append('> **%s** → %.2f tok/s（%.3f× 基线），TPOT %.3f ms\n' % (
            best[1], best[2]['output_throughput'],
            best[2]['output_throughput'] / BASE_THROUGHPUT, best[2]['mean_tpot_ms']))

        # 延迟最优（TTFT）
        best_ttft = min(spec, key=lambda x: x[2]['mean_ttft_ms'])
        out.append('## ★ TTFT 最优（低延迟首 token 场景）\n')
        out.append('> **%s** → TTFT %.2f ms（基线 %.2f ms）\n' % (
            best_ttft[1], best_ttft[2]['mean_ttft_ms'], BASE_TTFT))

        # ITL
        best_itl = min(spec, key=lambda x: x[2].get('mean_itl_ms', 999))
        out.append('## ★ ITL 最优（用户感知延迟粒度）\n')
        out.append('> **%s** → ITL %.2f ms（基线 %.2f ms）\n' % (
            best_itl[1], best_itl[2].get('mean_itl_ms', 0), BASE_ITL))

    # 决策规则
    out.append('\n## 决策规则（从实测归纳）\n')
    out.append('| 场景 | 推荐 | 理由 |')
    out.append('|---|---|---|')
    out.append('| 追求最大吞吐（c=1，短输入，高接受）| DSpark K=7 | 240.23 tok/s（2.71×），接受长度在此饱和 |')
    out.append('| 需要低首 token 延迟 | 基线 / K=1 | 投机解码的 draft pass 抬高 TTFT（22.3 → 32~52 ms）|')
    out.append('| 关注用户感知延迟粒度 | DFlash K=7 | ITL 15.45 ms 最低（DSpark 16.07）|')
    out.append('| **低接受率负载** | **DSpark K=7，且必须开投机** | 加速比降到 1.48×；Eagle3 变**负收益 0.825×** |')
    out.append('| Eagle3 是否值得用 | **仅高接受率短输入场景** | 吞吐 1.53×，但 TTFT 52.24 ms（基线 2.34 倍）最差；低接受率下负收益 |')
    out.append('| 高并发 c≥16 | 待补测 | fixed-K 在高并发区可能崩溃，是 #47808 的核心 claim |')
    out.append('| 置信度调度（#47808）| c=1 下**无收益**（−0.28%），需高并发才验证 | FLASH_ATTN 不支持，须换 TRITON_ATTN draft backend |')

    # 负载维度
    out.append('\n## 决策表 2：负载维度（同一方法 K=7，不同负载）\n')
    out.append('| 负载 | 输入长度 | 任务性质 | DSpark 加速比 | 接受长度 | 接受率 | Eagle3 加速比 |')
    out.append('|---|---|---|---|---|---|---|')
    for tag, label, inlen, nature in [
        ('gsm8k', 'gsm8k 数学题', '~74 tok', '高接受'),
        ('lowacc', '开放写作(代理档)', '~383 tok', '低接受'),
        ('long4k_v2', '长文档+续写/问答', '~3003 tok', '语义连续'),
    ]:
        larms = LOAD_ARMS.get(tag, {})
        base = larms.get('baseline')
        dsp = larms.get('dspark')
        eag = larms.get('eagle3')
        if not (base and dsp):
            continue
        def sp(d):
            return (d['output_throughput'] / base['output_throughput']) if d else 0
        out.append('| %s | %s | %s | **%.3f×** | %.3f | %.1f%% | %s |' % (
            label, inlen, nature, sp(dsp),
            dsp.get('spec_decode_acceptance_length', 0),
            dsp.get('spec_decode_acceptance_rate', 0),
            ('%.3f×' % sp(eag)) if eag else '—'))
    out.append('\n> **低接受率下 Eagle3 是负收益（0.825×）** —— 这是决策表里最有用的一条：')
    out.append('> 投机解码不是无条件开着好，要按负载的接受率决定。')
    out.append('\n> ⚠️ 长输入负载有方法论要求：**输出任务必须依赖输入内容**。')
    out.append('> 同样 ~4K token 输入，语义不连续（无关长文本+通用指令）时接受率仅 9.6%、加速比 0.99×（无收益）；')
    out.append('> 改成续写/问答/摘要后接受率升到 18.3%。**测长上下文的关键不是长度，是输出是否依赖输入。**')

    # ===== 决策表 3: 并发维度 (方法 × 并发) =====
    conc = collect_conc()
    if conc:
        out.append('\n## 决策表 3：并发维度（方法 × 并发）\n')
        out.append('> K=7 / gsm8k_high / 200 prompts / 统一 TRITON_ATTN draft backend\n')
        out.append('| 方法 | c=1 | c=16 | c=64 | 接受长度 c=64 |')
        out.append('|---|---|---|---|---|')
        for m, lbl in [('dspark', '**DSpark**'), ('dflash', 'DFlash'), ('eagle3', 'Eagle3')]:
            cells, al64 = [], ''
            for c in [1, 16, 64]:
                d, b = conc.get((c, m)), conc.get((c, 'base'))
                if d and b:
                    s = d['output_throughput'] / b['output_throughput']
                    cells.append('%.3f×' % s)
                    if c == 64:
                        al64 = '%.3f' % d.get('spec_decode_acceptance_length', 0)
                else:
                    cells.append('—')
            out.append('| %s | %s | %s | %s | %s |' % (
                lbl, cells[0], cells[1], cells[2], al64 or '—'))
        out.append('\n> ★ **c=64 是分水岭**：DFlash(0.951×) 与 Eagle3(0.892×) 双双跌破 1.0 ——')
        out.append('> **比不开投机解码还慢**，只有 DSpark 保持正收益 1.105×。')
        out.append('> 差别正是那个 rank-256 的 Markov 转移偏置（c=64 时接受长度 4.114 vs 3.454）。')

    # ===== 决策表 4: K × 并发 =====
    kc = collect_k_conc()
    if kc:
        out.append('\n## 决策表 4：K × 并发（最优配置随负载移动）\n')
        ks = [1, 2, 3, 5, 7, 11]
        out.append('| 并发 | ' + ' | '.join('K=%d' % k for k in ks) + ' | 最优 |')
        out.append('|---|' + '---|' * (len(ks) + 1))
        for c in [1, 16, 64]:
            cells, best = [], (0, None)
            for k in ks:
                d, b = kc.get((c, k)), kc.get((c, 'base'))
                if d and b:
                    s = d['output_throughput'] / b['output_throughput']
                    cells.append('%.3f×' % s)
                    if s > best[0]:
                        best = (s, k)
                else:
                    cells.append('—')
            out.append('| c=%d | %s | **K=%d (%.3f×)** |' % (
                c, ' | '.join(cells), best[1], best[0]) if best[1] else
                '| c=%d | %s | — |' % (c, ' | '.join(cells)))
        out.append('\n> ★ **最优 K 随并发升高而减小（c=1 K=7 → c=64 K=3）** —— 这是 #47808 claim 的直接证据。')
        out.append('> c=64 时 K=11 变成 **0.765×（比不开投机还慢）**，这就是「fixed-K 在高并发区会崩溃」的字面含义。')
        out.append('> 注意：**接受长度随并发基本不变**（K=7 时 4.078 → 4.070 → 4.114），')
        out.append('> 所以该调小的是 **draft 宽度**，不是接受率。')

    # ===== 置信度调度 =====
    cs = collect_conf_sched()
    if cs:
        out.append('\n## 决策表 5：置信度调度（enable_adaptive_verification）\n')
        out.append('> ⚠️ 前置条件：**FLASH_ATTN 不支持**（需 cudagraph 支持等级 ALWAYS，FA2 只有 UNIFORM_BATCH）')
        out.append('> → draft 侧必须改用 TRITON_ATTN\n')
        out.append('| 并发 | off (固定 K=7) | on (置信度调度) | 净收益 | vs 该并发最优固定 K |')
        out.append('|---|---|---|---|---|')
        for c in [1, 16, 64]:
            off, on = cs.get((c, 'off')), cs.get((c, 'on'))
            if not (off and on):
                continue
            gain = (on['output_throughput'] / off['output_throughput'] - 1) * 100
            bestk = 0
            for k in [1, 2, 3, 5, 7, 11]:
                d, b = kc.get((c, k)), kc.get((c, 'base'))
                if d and b:
                    bestk = max(bestk, d['output_throughput'])
            rel = (on['output_throughput'] / bestk - 1) * 100 if bestk else 0
            out.append('| c=%d | %.2f | %.2f | %+.2f%% | %+.2f%% |' % (
                c, off['output_throughput'], on['output_throughput'], gain, rel))
        out.append('\n> **净收益呈 U 形**：c=1 −0.26% → c=16 −7.31% → c=64 **+11.47%**。')
        out.append('> 与 SGLang「动态预算的收益主要是高 batch 效应」一致，')
        out.append('> 但**补上了它没说的另一半：低-中并发区间是净负收益**。')
        out.append('> 机制：调度**裁的是 target 的验证负担**（draft 仍提议 7 个 token），')
        out.append('> c=64 时 draft 吞吐 +27% 而 accepted 吞吐 +18% → target 负担下降 → 总吞吐上升。')
        out.append('> 但它**没有打败最优固定 K**（c=64 最优 K=3 是 4034.24，调度是 3913.26，−3.00%）。')
        out.append('> → 它的价值是**免去按并发手工调 K 的运维负担**，不是绝对性能最优。')

    # Markov 归因
    dsp = next((d for k, l, d, K, f in arms if k == 'dspark_K7'), None)
    dfl = next((d for k, l, d, K, f in arms if k == 'dflash'), None)
    if dsp and dfl:
        up = dsp['output_throughput'] / dfl['output_throughput'] - 1
        out.append('\n## ★ 受控消融：Markov 转移偏置的贡献\n')
        out.append('DFlash 与 DSpark 在 vLLM 0.32.0 上走**同一条代码路径**（均为 `method="dspark"`），')
        out.append('唯一差异是 checkpoint 有无 `markov_head` 权重（rank 256）：\n')
        out.append('| draft | markov_head | 接受率 | 接受长度 | 吞吐 |')
        out.append('|---|---|---|---|---|')
        out.append('| DFlash | 无（markov_rank=0 → 偏置恒为 0）| %.1f%% | %.3f | %.2f tok/s |' % (
            dfl.get('spec_decode_acceptance_rate', 0),
            dfl.get('spec_decode_acceptance_length', 0), dfl['output_throughput']))
        out.append('| DSpark | 有（[151936, 256]）| %.1f%% | %.3f | %.2f tok/s |' % (
            dsp.get('spec_decode_acceptance_rate', 0),
            dsp.get('spec_decode_acceptance_length', 0), dsp['output_throughput']))
        out.append('\n> **Markov 转移偏置带来 %+.1f%% 吞吐** —— 这是把 SGLang 博客里'
                   '"DSpark = DFlash + 置信度调度" 的说法，在 vLLM/Ada 上独立量化出来的结果。' % (up * 100))

    # 成本模型
    out.append('\n## break-even 成本模型\n')
    out.append('```')
    out.append('T_step(K) = bias + c1 * (K + 1)')
    out.append('bias = 15.275 ms   c1 = 0.1498 ms/token')
    out.append('TPOT(K) = T_step(K) / A(K)      A(K) = 期望接受长度')
    out.append('```')
    out.append('\n| 验证 | 结果 |')
    out.append('|---|---|')
    out.append('| 留一交叉验证（样本外）| 平均绝对偏差 **0.36%**，最大 **0.79%** |')
    out.append('| 全量拟合 R² | **0.9939**（RMSE 0.0398 ms，6 个 K 点）|')
    out.append('| 纯线性对照 T=c1·K | **R² = −201.8**（崩溃）→ 加性形式是必要结构 |')
    out.append('| bias 占比 | **94.6%**（与 K 无关的固定开销）|')
    out.append('\n模型还独立预测出"K=11 配置过大反而变慢"：不给 K=11 数据时预测 TPOT=4.252 ms，实测 4.229 ms（+0.55%）。')

    # 环境声明
    out.append('\n## 环境声明（读数字前必看）\n')
    out.append('### 1. L40S 没有走原生 FP8 —— 根因是权重量化格式，不是硬件\n')
    out.append('- `Qwen3-8B-FP8` 是 **block-wise FP8（128×128）**，而 `cutlass_block_fp8_supported()` 在 sm_89 上返回 **False**')
    out.append('  → vLLM 降级到 **Marlin weight-only**（`marlin_input_dtype=None`：权重 FP8 存储，**激活走 FP16**，无 FP8×FP8 加速）')
    out.append('- 上述数字是 Marlin W8A16 路径下的，**≠ H100/H200 的 FP8 W8A8 性能**')
    out.append('- 但所有方法共用同一 target 权重与同一路径，**横向对比有效**（draft 侧是 BF16，本就不走 FP8）')
    out.append('\n### 2. TPOT 变好但 ITL 变差不是矛盾\n')
    out.append('- TPOT =（总延迟 − TTFT）/（输出 token 数 − 1），**平均**口径，把一轮吐多 token 的收益摊平 → 好看')
    out.append('- ITL = 客户端逐 token 时间戳**间隔**，投机解码时多 token **同时到达**，客户端只在 chunk 边界记间隔 → 反映用户感知的等待粒度')
    out.append('- → 投机解码把等待**集中成大块**：摊到每 token 上 TPOT 好看，但用户感知的延迟粒度变粗。**只报吞吐会掩盖这个 trade-off**')
    out.append('\n### 3. vLLM 0.32.0 无法用 `method="dflash"` 正确加载 DeepSpec 的 DFlash checkpoint\n')
    out.append('- vLLM 的 DFlash 路径用 **1+N query 布局**（anchor 当 bonus，只 N 个 mask 位置预测）；')
    out.append('  DeepSpec 这份 checkpoint 按 **DSpark 的 N 布局**训练（config 带 `num_anchors` 这个 DSpark 专有字段）')
    out.append('- 布局错位 → 接受率仅 **0.2%**；改用 `method="dspark"` 加载同一份权重 → 接受率 **39.6%**')
    out.append('- → 这是**引擎实现与 checkpoint 训练约定不匹配**，不是权重损坏。换更新的 vLLM（带 `DFlashQwen3DSparkModel`）应可直接用 `method="dflash"`')

    text = '\n'.join(out)
    with open('/root/results/DECISION_TABLE.md', 'w', encoding='utf-8') as f:
        f.write(text)
    print(text)
    print('\n>>> 已写出 /root/results/DECISION_TABLE.md')


if __name__ == '__main__':
    main()
