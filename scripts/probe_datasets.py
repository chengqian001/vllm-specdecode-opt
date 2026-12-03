#!/usr/bin/env python3
"""探测可用的长文本/文学文本数据源（后台运行, 结果写文件）"""
import os
import json
import traceback

os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
os.environ['HF_HUB_DISABLE_XET'] = '1'
os.environ['HF_HOME'] = '/root/rivermind-data/hf_cache'

OUT = '/root/logs/dataset_probe.json'

CANDS = [
    ('wikitext', 'Salesforce/wikitext'),
    ('longbench', 'THUDM/LongBench'),
    ('openwebtext', 'stas/openwebtext-10k'),
    ('bookcorpus', 'bookcorpus/bookcorpus'),
    ('gutenberg', 'sedthh/gutenberg_english'),
    ('poetry', 'merve/poetry'),
    ('essays', 'qwedsacf/ivypanda-essays'),
    ('fineweb', 'HuggingFaceFW/fineweb'),
]


def probe(repo):
    from huggingface_hub import HfApi
    api = HfApi()
    fs = api.list_repo_files(repo, repo_type='dataset')
    pq = [f for f in fs if f.endswith('.parquet')]
    tj = [f for f in fs if f.endswith(('.json', '.jsonl', '.txt'))]
    return {'n_files': len(fs), 'parquet': pq[:6], 'other': tj[:6]}


def main():
    results = {}
    for tag, repo in CANDS:
        try:
            r = probe(repo)
            results[tag] = {'repo': repo, 'status': 'OK', **r}
            print('%-12s %-34s OK  %d files, parquet=%d' % (tag, repo, r['n_files'], len(r['parquet'])), flush=True)
        except Exception as e:
            results[tag] = {'repo': repo, 'status': 'FAIL', 'err': '%s: %s' % (type(e).__name__, str(e)[:120])}
            print('%-12s %-34s FAIL %s' % (tag, repo, type(e).__name__), flush=True)
    with open(OUT, 'w') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print('WROTE', OUT)


if __name__ == '__main__':
    main()
