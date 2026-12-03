#!/usr/bin/env python3
"""长输入负载 v2 —— 让输出任务真正依赖输入内容

v1 的方法论问题:
  输入 = 维基百科文章(高熵事实文本), 输出任务 = "写一段短文" → **输入输出语义不连续**
  → draft 看不到可预测的延续 → 接受率极低(实测 8.7%)
  → 测到的是"长无关上下文下的接受率", 而不是"长上下文对 draft 的帮助"

v2 修正:
  输出任务**必须依赖输入内容**, 这样 draft 的前缀才有预测价值:
    - 续写 (continue): 让模型接着文章往下写
    - 问答 (QA): 先给文章, 再问一个能从文章里找到答案的问题
    - 摘要 (summarize): 总结文章 → 输出会大量复用文章里的词
  → 三种任务都让目标序列与输入强相关

  这样测出的接受率才反映"上下文长度对 draft 质量的帮助"。
"""
import json
import os
import random
import re
import hashlib
import glob

os.environ.setdefault('HF_ENDPOINT', 'https://hf-mirror.com')
os.environ.setdefault('HF_HOME', '/root/rivermind-data/hf_cache')

OUT = '/root/bench_data'
WIKI = sorted(glob.glob(os.path.join(
    '/root/rivermind-data/hf_cache/hub',
    'datasets--Salesforce--wikitext/snapshots/*/wikitext-103-raw-v1/*.parquet')))


def load_articles(max_chars=80_000_000):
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
        cur, title = [], None
        for v in df['text'].tolist():
            s = str(v).strip()
            if not s:
                continue
            if s.startswith('=') and s.endswith('=') and len(s) < 120:
                if cur:
                    a = ' '.join(cur)
                    if len(a) > 3000:
                        arts.append((title or 'Article', a))
                        total += len(a)
                cur, title = [], s.strip('= ').strip()
                continue
            cur.append(s)
        if cur:
            a = ' '.join(cur)
            if len(a) > 3000:
                arts.append((title or 'Article', a))
                total += len(a)
        if total > max_chars:
            break
    print('  wikitext 文章: %d 篇 (%.1f MB)' % (len(arts), total / 1e6))
    return arts


# 任务模板: 输出与输入强相关
TASKS = [
    ("continue", "Please continue writing the text above from where it stops. Write about 200 words, "
                 "keeping the same topic, style and vocabulary."),
    ("continue", "继续写上面的内容，从它中断的地方接着写大约 200 字，保持同样的主题、风格和用词。"),
    ("qa", "Based on the passage above, answer this question in about 150 words: "
           "What are the main points and details described in the text?"),
    ("qa", "请根据上面的文章，用大约 150 字回答：这篇文章的主要内容和细节是什么？"),
    ("summarize", "Summarize the passage above in about 150 words. Include the key facts, "
                  "names and numbers that appear in it."),
    ("summarize", "请把上面的文章总结成 150 字左右，要包含文中出现的关键事实、人名和数字。"),
]


def build(arts, target_tokens, n, tag, tok, seed):
    path = os.path.join(OUT, 'long_%s.jsonl' % tag)
    random.seed(seed)
    made, attempts = 0, 0
    # 预计算: 文章长度 → 可用窗口
    with open(path, 'w', encoding='utf-8') as f:
        while made < n and attempts < n * 2000:
            attempts += 1
            title, body = random.choice(arts)
            if len(body) < target_tokens:
                continue
            # 取文章前段作为上下文 (从文章开头取, 保证任务与内容强相关)
            win = random.randint(int(target_tokens * 1.6), int(target_tokens * 3.2))
            win = min(win, len(body))
            ctx = body[:win]
            kind, task = random.choice(TASKS)
            prompt = ('===== 以下是一篇文章 =====\n%s\n\n===== 文章结束 =====\n\n%s'
                      % (ctx, task))
            L = len(tok(prompt, add_special_tokens=False).input_ids)
            # 放宽到 0.7~1.6 倍, 只要落在目标附近即可 (目的是"长输入", 不是精确 4K)
            if not (target_tokens * 0.7 <= L <= target_tokens * 1.6):
                continue
            f.write(json.dumps({'prompt': prompt, '_kind': kind}, ensure_ascii=False) + '\n')
            made += 1
            if made % 20 == 0:
                print('    %s: %d/%d' % (tag, made, n))
    print('  写出 %s (%d 条)' % (path, made))
    return path


def main():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained('/root/qwen3-8b-fp8')
    arts = load_articles()
    if not arts:
        print('无素材')
        return
    build(arts, 4096, 60, '4k_v2', tok, 20261101 + 4096 + 1)


if __name__ == '__main__':
    main()
