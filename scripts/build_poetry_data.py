#!/usr/bin/env python3
"""构造低接受率负载 v2 —— 真实文学/论述文本, 严格去重

v1 的问题: 抓到的是 vLLM 技术文档, 且采样重复度高 → prefix cache 命中 → 接受率被污染。
v2 修正:
  1. 源: mmlu 的长文本科目 (professional_law / international_law) —— 真实人类撰写文本
     + Project Gutenberg 风格英文散文 (从 mmlu 英文文本中筛出文学性段落)
  2. 严格去重: 同一段文本不重复使用, 避免 prefix cache 复用
  3. 覆盖: 中英文混合的"创作/续写"任务 → token 熵高 → 接受率低
"""
import json
import os
import random
import re
import hashlib

os.environ.setdefault('HF_ENDPOINT', 'https://hf-mirror.com')
os.environ.setdefault('HF_HOME', '/root/rivermind-data/hf_cache')
os.environ.setdefault('HF_HUB_DISABLE_XET', '1')

OUT = '/root/bench_data/poetry_lowacc.jsonl'
N = 100
MM = '/root/rivermind-data/hf_cache/hub/datasets--cais--mmlu/snapshots'


def collect_texts():
    import pandas as pd
    texts = []
    seen = set()
    subjects = ['professional_law', 'international_law', 'history', 'philosophy',
                'public_relations', 'high_school_geography', 'prehistory',
                'high_school_psychology', 'formal_logic', 'logical_fallacies']
    for subj in subjects:
        d = os.path.join(MM, 'c30699e8356da336a370243923dbaf21066bb9fe', subj)
        if not os.path.isdir(d):
            continue
        for f in os.listdir(d):
            if not f.endswith('.parquet'):
                continue
            try:
                df = pd.read_parquet(os.path.join(d, f))
            except Exception as e:
                print('  skip %s/%s: %s' % (subj, f, type(e).__name__))
                continue
            col = 'question' if 'question' in df.columns else df.columns[0]
            for v in df[col].tolist():
                t = re.sub(r'\s+', ' ', str(v)).strip()
                if len(t) < 400:
                    continue
                h = hashlib.md5(t[:200].encode()).hexdigest()
                if h in seen:
                    continue
                seen.add(h)
                texts.append(t)
            print('  %s: %d 条累计' % (subj, len(texts)))
    return texts


def pick_literary(texts, n=300):
    """筛出偏文学性的段落: 句子多、有叙事感、无大量代码符号"""
    out = []
    for t in texts:
        # 排除代码/表格/法律条号密集的
        if t.count('|') > 3 or t.count('{') > 2 or re.search(r'\b\d{4}\)\s', t):
            continue
        sents = re.split(r'(?<=[.!?])\s+', t)
        sents = [s for s in sents if 30 < len(s) < 400]
        if len(sents) < 4:
            continue
        # 文学性启发: 形容词/叙事动词密度高, 少数字母数字
        alpha_ratio = sum(c.isalpha() or c == ' ' for c in t) / max(len(t), 1)
        if alpha_ratio < 0.85:
            continue
        out.append(' '.join(sents[:random.randint(4, min(10, len(sents)))]))
    random.shuffle(out)
    return out[:n]


TASKS_EN = [
    "Write a short passage of about 200 words that continues the style and mood of the text above.",
    "Continue the passage above for about 200 words, keeping the same voice and imagery.",
    "Using similar imagery and rhythm, compose a new paragraph of about 180 words.",
    "Rewrite the scene above in your own words, roughly 200 words, keeping the atmosphere.",
]
TASKS_ZH = [
    "请模仿上面的文体与氛围，写一段 200 字左右的新内容。",
    "请以同样的风格续写一小节，约 200 字，保持意象与语调一致。",
    "用类似的意象和节奏创作一段新的短文，150 字左右。",
    "请用你自己的话重写上面的场景，约 200 字，保留原有的氛围。",
]


def main():
    print('收集 mmlu 文本...')
    texts = collect_texts()
    if not texts:
        print('无 mmlu 文本')
        return
    print('  原始 %d 条' % len(texts))

    literary = pick_literary(texts)
    print('  筛出文学性段落 %d 条' % len(literary))
    if len(literary) < N:
        literary = literary + random.sample(texts, min(N, len(texts)))

    random.seed(20261101)
    seen_prefix = set()
    made = 0
    attempts = 0
    with open(OUT, 'w', encoding='utf-8') as f:
        while made < N and attempts < N * 40:
            attempts += 1
            t = random.choice(literary)
            # 严格去重: 同一段不重复 (防止 prefix cache 命中)
            h = hashlib.md5(t[:120].encode()).hexdigest()
            if h in seen_prefix:
                continue
            seen_prefix.add(h)
            task = random.choice(TASKS_EN + TASKS_ZH)
            prompt = 'Below is a passage.\n\n%s\n\n%s' % (t, task)
            f.write(json.dumps({'prompt': prompt}, ensure_ascii=False) + '\n')
            made += 1
    print('写出 %s (%d 条)' % (OUT, made))

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained('/root/qwen3-8b-fp8')
    lens = []
    with open(OUT) as fh:
        for line in fh:
            lens.append(len(tok(json.loads(line)['prompt'], add_special_tokens=False).input_ids))
    lens.sort()
    print('  prompt token: p50=%d p90=%d max=%d' % (
        lens[len(lens) // 2], lens[int(len(lens) * 0.9)], lens[-1]))


if __name__ == '__main__':
    main()
