#!/usr/bin/env python3
"""补充负载构建 v5 —— 按官方口径修正

修正点(基于实查的博客/论文/模型卡):
  1. **长输入只做 4K**: DSpark 论文自己的延迟测量 context 就是 {512,1024,2048,4096};
     SGLang DSpark 博客主场景是 1K in/1K out; 80K 只在"长上下文对比"里出现一次。
     → 4K 足够覆盖"输入长度"维度, 80K 边际收益低且构造代价高。
  2. **低接受率负载改用官方口径**: Ling-3.0-dspark 模型卡的接受长度表用
     GSM8K(高) / MT-Bench / Alpaca / Arena-Hard-v2(低)。
     我的 GSM8K 已经覆盖"高接受", 低接受档应取 **Alpaca / MT-Bench / Arena-Hard** 这类
     开放指令跟随数据, 而不是我之前随手造的 poetry(实际是中接受散文)。
  3. wikitext 作为长输入素材 (真实人类写作), 已下载成功 (44893 篇文章/120MB)

素材可用性实测:
  wikitext  ✅ 已缓存, 44893 篇文章
  merve/poetry / ivypanda-essays  ❌ HF 镜像下载失败
  长输入用 wikitext; 低接受负载若拿不到官方数据 → 用 wikitext + 明确标注为"代理负载"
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
CACHE = '/root/rivermind-data/hf_cache/hub'
WIKI = sorted(glob.glob(os.path.join(
    CACHE, 'datasets--Salesforce--wikitext/snapshots/*/wikitext-103-raw-v1/*.parquet')))


def load_wikitext_articles(max_chars=150_000_000):
    """按文章切 wikitext (标题, 正文)"""
    import pandas as pd
    arts = []
    total = 0
    for f in WIKI:
        try:
            df = pd.read_parquet(f)
        except Exception as e:
            print('  skip %s: %s' % (os.path.basename(f), type(e).__name__))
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
                    if len(a) > 1500:
                        arts.append((title or 'Article', a))
                        total += len(a)
                cur, title = [], s.strip('= ').strip()
                continue
            cur.append(s)
        if cur:
            a = ' '.join(cur)
            if len(a) > 1500:
                arts.append((title or 'Article', a))
                total += len(a)
        if total > max_chars:
            break
    print('  wikitext: %d 篇文章, 共 %.1f MB' % (len(arts), total / 1e6))
    return arts


def try_official_lowacc():
    """尝试拿官方口径的低接受率数据集 (Alpaca / MT-Bench / Arena-Hard)"""
    import pandas as pd
    from huggingface_hub import hf_hub_download
    cands = [
        ('tatsu-lab/alpaca', 'alpaca'),
        ('HuggingFaceH4/ultrachat_200k', 'ultrachat'),
        ('lmsys/chatbot_arena_conversations', 'arena'),
    ]
    out = []
    for repo, tag in cands:
        try:
            p = hf_hub_download(repo, 'data/train-00000-of-00001.parquet', repo_type='dataset')
            df = pd.read_parquet(p)
            for c in df.columns:
                if df[c].dtype != object:
                    continue
                for v in df[c].tolist():
                    s = re.sub(r'\s+', ' ', str(v)).strip()
                    if 200 < len(s) < 4000:
                        out.append(s)
                break
            print('  %s → %d 段' % (repo, len(out)))
            if len(out) > 200:
                return out
        except Exception as e:
            print('  %s 不可用: %s' % (repo, type(e).__name__))
    return out


def build_long(arts, target_tokens, n, tag, tok, seed):
    """按 token 精确控制长度; 每条样本用不同文章的不同窗口"""
    path = os.path.join(OUT, 'long_%s.jsonl' % tag)
    random.seed(seed)
    titles = [t for t, _ in arts]
    bodies = [b for _, b in arts]
    HEAD = ('以下是一段参考资料，请阅读后回答最后的问题。\n\n'
            '===== 参考资料开始 =====\n')
    TAIL = ('\n===== 参考资料结束 =====\n\n'
            '请用中文写一段 200 字左右的短文，主题自选，要求语句通顺、内容连贯。')
    head_ids = len(tok(HEAD, add_special_tokens=False).input_ids)
    tail_ids = len(tok(TAIL, add_special_tokens=False).input_ids)
    budget = target_tokens - head_ids - tail_ids

    made, attempts = 0, 0
    with open(path, 'w', encoding='utf-8') as f:
        while made < n and attempts < n * 300:
            attempts += 1
            # 随机挑文章, 取随机窗口, 直到 token 数够了
            blocks, cur_ids = [], 0
            for _ in range(60):
                i = random.randrange(len(bodies))
                body = bodies[i]
                # 窗口长度按字符估: 英文约 4 char/token
                win_chars = random.randint(800, 2600)
                st = random.randrange(0, max(1, len(body) - win_chars))
                seg = body[st:st + win_chars]
                seg_ids = len(tok(seg, add_special_tokens=False).input_ids)
                blocks.append('### %s\n%s' % (titles[i], seg))
                cur_ids += seg_ids
                if cur_ids >= budget:
                    break
            if cur_ids < budget * 0.85:
                continue
            doc = '\n\n'.join(blocks)
            prompt = HEAD + doc + TAIL
            L = len(tok(prompt, add_special_tokens=False).input_ids)
            if not (target_tokens * 0.85 <= L <= target_tokens * 1.25):
                continue
            f.write(json.dumps({'prompt': prompt}, ensure_ascii=False) + '\n')
            made += 1
            if made % 20 == 0:
                print('    %s: %d/%d' % (tag, made, n))
    print('  写出 %s (%d 条)' % (path, made))
    return path


LOWACC_TASKS = [
    "Summarize the following passage in about 150 words, keeping the key points.",
    "Write a detailed answer to the request below. Explain your reasoning clearly.",
    "Continue the conversation below naturally, staying on topic and helpful.",
    "Answer the following instruction. Be thorough and well organized.",
]
LOWACC_TASKS_ZH = [
    "请把下面这段内容总结成 150 字左右，保留关键要点。",
    "请详细回答下面的问题，把推理过程讲清楚。",
    "请自然地继续下面的对话，保持话题连贯、内容有用。",
    "请回答下面的指令，写得详尽、有条理。",
]


def build_lowacc(texts, tok, n=100, name='lowacc'):
    path = os.path.join(OUT, '%s.jsonl' % name)
    random.seed(20261101)
    made, attempts, seen = 0, 0, set()
    with open(path, 'w', encoding='utf-8') as f:
        while made < n and attempts < n * 80:
            attempts += 1
            t = random.choice(texts)
            h = hashlib.md5(t[:120].encode()).hexdigest()
            if h in seen:
                continue
            seen.add(h)
            task = random.choice(LOWACC_TASKS + LOWACC_TASKS_ZH)
            f.write(json.dumps({'prompt': 'Below is a passage.\n\n%s\n\n%s' % (t, task)},
                               ensure_ascii=False) + '\n')
            made += 1
    lens = []
    with open(path) as fh:
        for line in fh:
            lens.append(len(tok(json.loads(line)['prompt'], add_special_tokens=False).input_ids))
    lens.sort()
    print('  写出 %s (%d 条) token p50=%d p90=%d' % (
        path, made, lens[len(lens) // 2], lens[int(len(lens) * 0.9)]))
    return path


def main():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained('/root/qwen3-8b-fp8')
    os.makedirs(OUT, exist_ok=True)

    print('[1/3] 长输入素材: wikitext (真实人类写作)')
    arts = load_wikitext_articles()
    if arts:
        build_long(arts, 4096, 60, '4k', tok, 20261101 + 4096)

    print('\n[2/3] 低接受率负载: 官方数据集优先')
    low = try_official_lowacc()
    if low:
        print('  用官方数据构建')
        build_lowacc(low, tok, 100, 'lowacc_official')
    else:
        print('  官方数据不可用 → 用 wikitext 文章作为代理负载(标注)')
        proxy = [b for _, b in arts[:4000]] if arts else []
        if proxy:
            build_lowacc(proxy, tok, 100, 'lowacc_proxy')

    print('\n[3/3] 清理无效产物')
    for f in ['long_80k.jsonl']:
        p = os.path.join(OUT, f)
        if os.path.exists(p) and os.path.getsize(p) == 0:
            os.remove(p)
            print('  删除空文件', p)


if __name__ == '__main__':
    main()
