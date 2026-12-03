#!/usr/bin/env python3
"""低接受率负载（代理版）—— 纯本地构造, 不依赖网络

背景:
  官方口径应使用 Alpaca / MT-Bench / Arena-Hard (Ling-3.0-dspark 模型卡的低接受档:
  Alpaca 3.51, MT-Bench 3.92, Arena-Hard 3.72)。但 HF 镜像下载这些全部超时。
  → 用本地已缓存的 wikitext (真实人类写作) 构造**开放指令跟随**任务作为代理。
  → **必须在结果里标注这是代理负载**, 不能声称等价于 Alpaca。

与 gsm8k 的关键差异 (这才是"低接受率"的来源):
  - gsm8k: 数学题, 答案模式强, 目标序列熵低 → 接受率高
  - 代理档: 自由写作/摘要/续写, 目标序列熵高 → 接受率低
"""
import json
import os
import random
import re
import hashlib
import glob

os.environ.setdefault('HF_HOME', '/root/rivermind-data/hf_cache')
OUT = '/root/bench_data'
WIKI = sorted(glob.glob(os.path.join(
    '/root/rivermind-data/hf_cache/hub',
    'datasets--Salesforce--wikitext/snapshots/*/wikitext-103-raw-v1/*.parquet')))

# 开放性任务模板 —— 目标输出熵高 → 接受率低
TASKS = [
    "Summarize the following passage in about 150 words, keeping the key points.",
    "Write a detailed, thoughtful response to the passage below. Explain your reasoning.",
    "Continue the text below naturally for about 200 words, staying consistent in tone.",
    "Answer the following request. Be thorough and well organized.",
    "Critique the following passage and suggest how it could be improved.",
    "Rewrite the following passage in a different style, keeping the same meaning.",
]
TASKS_ZH = [
    "请把下面这段内容总结成 150 字左右，保留关键要点。",
    "请针对下面这段内容写一段详尽、有思考的回答，解释你的推理过程。",
    "请自然地续写下面这段文字约 200 字，保持语气一致。",
    "请回答下面的请求，写得详尽、有条理。",
    "请评析下面这段内容，并指出可以改进的地方。",
    "请用不同的风格重写下面这段文字，保持含义不变。",
]


def load_articles(max_chars=60_000_000):
    import pandas as pd
    arts = []
    total = 0
    for f in WIKI:
        try:
            df = pd.read_parquet(f)
        except Exception:
            continue
        if 'text' not in df.columns:
            continue
        cur = []
        for v in df['text'].tolist():
            s = str(v).strip()
            if not s:
                continue
            if s.startswith('=') and s.endswith('=') and len(s) < 120:
                if cur:
                    a = ' '.join(cur)
                    if len(a) > 2000:
                        arts.append(a)
                        total += len(a)
                cur = []
                continue
            cur.append(s)
        if cur:
            a = ' '.join(cur)
            if len(a) > 2000:
                arts.append(a)
                total += len(a)
        if total > max_chars:
            break
    print('  wikitext 文章: %d 篇 (%.1f MB)' % (len(arts), total / 1e6))
    return arts


def main():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained('/root/qwen3-8b-fp8')
    arts = load_articles()
    if not arts:
        print('无素材')
        return

    random.seed(20261101)
    path = os.path.join(OUT, 'lowacc_proxy.jsonl')
    made, attempts, seen = 0, 0, set()
    with open(path, 'w', encoding='utf-8') as f:
        while made < 100 and attempts < 100 * 80:
            attempts += 1
            art = random.choice(arts)
            # 取随机窗口, 保证不同样本不共享前缀 → 避免 prefix cache 虚高
            w = random.randint(900, 2200)
            st = random.randrange(0, max(1, len(art) - w))
            seg = art[st:st + w]
            h = hashlib.md5(seg[:120].encode()).hexdigest()
            if h in seen:
                continue
            seen.add(h)
            task = random.choice(TASKS + TASKS_ZH)
            f.write(json.dumps({'prompt': 'Below is a passage.\n\n%s\n\n%s' % (seg, task)},
                               ensure_ascii=False) + '\n')
            made += 1

    lens = []
    with open(path) as fh:
        for line in fh:
            lens.append(len(tok(json.loads(line)['prompt'], add_special_tokens=False).input_ids))
    lens.sort()
    print('  写出 %s (%d 条) token p50=%d p90=%d' % (
        path, made, lens[len(lens) // 2], lens[int(len(lens) * 0.9)]))
    print('  [标注] 这是**代理低接受率负载**, 非官方 Alpaca/MT-Bench; 报告中必须说明')

    # 清掉旧的 poetry (实为中接受散文, 会污染结论)
    old = os.path.join(OUT, 'poetry_lowacc.jsonl')
    if os.path.exists(old):
        os.rename(old, old + '.deprecated')
        print('  poetry_lowacc.jsonl → .deprecated (实为中接受散文)')


if __name__ == '__main__':
    main()
