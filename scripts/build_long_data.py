#!/usr/bin/env python3
"""构造长输入 (4K / 80K) 测试数据

原则（spec 要求测"接受率随上下文长度变化"，不是凑长度）:
  - 用**真实文本**拼接，不用重复同一段 —— 重复文本会触发 prefix cache / ngram 匹配，接受率虚高
  - 从不同文档抽取，拼成一段连贯的问答 prompt
  - 保留一个"指令"尾巴，让模型有可生成的内容

数据源优先级:
  1. 本地已有的 gsm8k (短) —— 不足以做长输入
  2. HF 镜像可达的公开数据集（mmlu / LongBench 等）
  3. 退化方案：用本地已有真实文本（README / 文档）拼 —— 但要标记来源
"""
import json
import os
import random
import re

os.environ.setdefault('HF_ENDPOINT', 'https://hf-mirror.com')
os.environ.setdefault('HF_HOME', '/root/rivermind-data/hf_cache')

OUT_DIR = '/root/bench_data'
TARGETS = {'4k': 4096, '80k': 81920}
N_PER_TARGET = 100  # 每档 100 条


def clean_text(t):
    t = re.sub(r'\s+', ' ', str(t)).strip()
    return t


def gather_source_texts(limit_docs=400):
    """抓取真实文本语料：优先 HF 数据集，退化到本地文件"""
    texts = []
    src_desc = []

    # 1) 试 HF mmlu 的 parquet（含 question 长文本的科目如 law / history）
    try:
        import pandas as pd
        from huggingface_hub import HfApi, hf_hub_download
        api = HfApi()
        files = api.list_repo_files('cais/mmlu', repo_type='dataset')
        # 挑文本量大的科目
        subjects = ['professional_law', 'history', 'international_law', 'philosophy',
                    'public_relations', 'high_school_geography', 'prehistory']
        picked = []
        for s in subjects:
            cand = [f for f in files if f.startswith(s + '/')]
            if cand:
                picked.append((s, cand[0]))
        for subj, fn in picked:
            try:
                p = hf_hub_download('cais/mmlu', fn, repo_type='dataset')
                df = pd.read_parquet(p)
                col = 'question' if 'question' in df.columns else df.columns[0]
                for v in df[col].tolist():
                    v = clean_text(v)
                    if len(v) > 800:
                        texts.append(v)
                src_desc.append('mmlu/%s' % subj)
            except Exception as e:
                print('  skip mmlu/%s: %s' % (subj, type(e).__name__))
            if len(texts) > limit_docs:
                break
    except Exception as e:
        print('  HF 不可用: %s: %s' % (type(e).__name__, str(e)[:100]))

    # 2) 退化：本地真实文本（vLLM 源码 docstring、README、许可证等）
    if len(texts) < 50:
        local_sources = [
            '/opt/conda/lib/python3.12/site-packages/vllm',
            '/root/rivermind-data/modelscope/models/deepseek-ai--dspark_qwen3_8b_block7/snapshots/master',
        ]
        n = 0
        for root in local_sources:
            for dirpath, _, files in os.walk(root):
                for f in files:
                    if not f.endswith(('.md', '.txt', '.py')):
                        continue
                    p = os.path.join(dirpath, f)
                    try:
                        if os.path.getsize(p) > 20 * 1024 * 1024:
                            continue
                        with open(p, 'r', encoding='utf-8', errors='ignore') as fh:
                            t = clean_text(fh.read())
                        if len(t) > 1500:
                            texts.append(t)
                            n += 1
                    except Exception:
                        pass
                    if n > limit_docs or len(texts) > limit_docs * 2:
                        break
                if n > limit_docs:
                    break
            if n > limit_docs:
                break
        src_desc.append('local-files(%d)' % n)

    return texts, src_desc


def build():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained('/root/qwen3-8b-fp8')

    print('抓取源文本...')
    texts, src = gather_source_texts()
    print('  源:', src, ' 文本块数:', len(texts))
    if not texts:
        print('没有可用源文本')
        return

    # 每条长样本 = 随机取若干文本块拼成"文档"，再挂一个任务尾巴
    random.seed(1234)
    for tag, target in TARGETS.items():
        os.makedirs(OUT_DIR, exist_ok=True)
        path = os.path.join(OUT_DIR, 'long_%s.jsonl' % tag)
        made = 0
        with open(path, 'w', encoding='utf-8') as f:
            attempts = 0
            while made < N_PER_TARGET and attempts < N_PER_TARGET * 30:
                attempts += 1
                blocks = []
                cur = 0
                while cur < target:
                    t = random.choice(texts)
                    blocks.append(t)
                    cur += len(t)
                doc = '\n\n'.join(blocks)
                # 任务尾巴：让模型有可生成内容（且任务本身与长文无关 → 测"长上下文下的接受率"）
                prompt = (
                    "以下是一段参考资料，请阅读后回答最后的问题。\n\n"
                    "===== 参考资料开始 =====\n"
                    + doc[: target * 6] +
                    "\n===== 参考资料结束 =====\n\n"
                    "请用中文写一段 200 字左右的短文，主题自选，要求语句通顺、内容连贯。"
                )
                ids = tok(prompt, add_special_tokens=False).input_ids
                if len(ids) < target * 0.7 or len(ids) > target * 1.4:
                    continue
                f.write(json.dumps({'prompt': prompt}, ensure_ascii=False) + '\n')
                made += 1
                if made % 25 == 0:
                    print('  %s: %d/%d' % (tag, made, N_PER_TARGET))
        print('  写出 %s (%d 条)' % (path, made))


if __name__ == '__main__':
    build()
