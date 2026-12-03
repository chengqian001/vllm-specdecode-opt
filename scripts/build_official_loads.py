#!/usr/bin/env python3
"""从魔搭下载的三个官方数据集构建标准负载

数据来源 (全部来自 ModelScope, 已 git clone 到本地):
  - Arena-Hard : AI-ModelScope/arena-hard-auto-v0.1      → test.jsonl (500 条, question 字段)
  - MT-Bench   : lmsys/mt_bench_human_judgments         → human-*.parquet (3355 条多轮对话)
  - Alpaca     : YorickHe/alpaca_data_cleaned           → alpaca_data_cleaned.csv (instruction/input/output)

输出统一为 HF 的 custom dataset 格式 ({"prompt": ...}) :
  /root/bench_data/{arena_hard,mt_bench,alpaca}.jsonl

★ 与之前的 lowacc_proxy 的区别:
  lowacc_proxy 是我用 wikitext 造的**代理档**;
  这三个是**官方口径**数据集, 用于替换它 → 让接受率数字可与模型卡/论文对齐。
"""
import json
import os
import csv
import glob
import sys

csv.field_size_limit(10 ** 9)

OUT = sys.argv[1] if len(sys.argv) > 1 else '/root/bench_data'
SRC = sys.argv[2] if len(sys.argv) > 2 else '.'
os.makedirs(OUT, exist_ok=True)


def w(path, rows):
    with open(path, 'w', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    print('  写出 %s (%d 条)' % (path, len(rows)))


# ---------- Arena-Hard ----------
def build_arena_hard():
    fs = glob.glob(os.path.join(SRC, 'mstest', '*.jsonl'))
    if not fs:
        print('  Arena-Hard: 未找到源文件, 跳过')
        return
    rows = []
    for line in open(fs[0], encoding='utf-8'):
        d = json.loads(line)
        q = (d.get('question') or '').strip()
        if not q:
            continue
        rows.append({'prompt': q, '_capability': d.get('capability', '')})
    # Arena-Hard 官方是 500 条; 去重后取前 100 条做 bench (与其它负载等量)
    seen, uniq = set(), []
    for r in rows:
        k = r['prompt'][:120]
        if k in seen:
            continue
        seen.add(k)
        uniq.append(r)
    print('  Arena-Hard: 原始 %d 条, 去重后 %d 条' % (len(rows), len(uniq)))
    w(os.path.join(OUT, 'arena_hard.jsonl'), uniq[:100])


# ---------- MT-Bench ----------
def build_mt_bench():
    import pandas as pd
    fs = glob.glob(os.path.join(SRC, 'ms_mt_bench', 'data', 'human-*.parquet'))
    if not fs:
        print('  MT-Bench: 未找到源文件, 跳过')
        return
    df = pd.read_parquet(fs[0])
    # 从 conversation_a 提取第一轮的 user 问题
    # 注意: conversation_a 是 numpy.ndarray(list of dict), 不是 JSON 字符串
    seen, rows = set(), []
    for _, r in df.iterrows():
        conv = r.get('conversation_a')
        if conv is None:
            continue
        msgs = list(conv) if not isinstance(conv, str) else None
        if msgs is None:
            try:
                msgs = json.loads(conv)
            except Exception:
                continue
        if not msgs:
            continue
        q = (msgs[0].get('content') or '').strip()
        if len(q) < 20:
            continue
        k = q[:120]
        if k in seen:
            continue
        seen.add(k)
        rows.append({'prompt': q, '_turn': int(r.get('turn', 1)), '_qid': int(r.get('question_id', 0))})
    print('  MT-Bench: 去重后 %d 条 (turn 分布: %s)' % (
        len(rows), dict(__import__('collections').Counter(r['_turn'] for r in rows))))
    w(os.path.join(OUT, 'mt_bench.jsonl'), rows[:100])


# ---------- Alpaca ----------
def build_alpaca():
    fs = glob.glob(os.path.join(SRC, 'ms_alpaca_cleaned', '*.csv'))
    if not fs:
        print('  Alpaca: 未找到源文件, 跳过')
        return
    rows = []
    with open(fs[0], encoding='utf-8') as f:
        for d in csv.DictReader(f):
            ins = (d.get('instruction') or '').strip()
            inp = (d.get('input') or '').strip()
            if not ins or len(ins) < 15:
                continue
            # Alpaca 的 input 字段是可选上下文, 有则拼进 prompt
            p = ins if not inp else ('%s\n\n%s' % (ins, inp))
            rows.append({'prompt': p, '_has_input': bool(inp)})
    print('  Alpaca: %d 条 (其中带 input 的 %d 条)' % (
        len(rows), sum(1 for r in rows if r['_has_input'])))
    w(os.path.join(OUT, 'alpaca.jsonl'), rows[:100])


if __name__ == '__main__':
    print('[1/3] Arena-Hard')
    build_arena_hard()
    print('[2/3] MT-Bench')
    build_mt_bench()
    print('[3/3] Alpaca')
    build_alpaca()
    print('\n完成 ->', OUT)
