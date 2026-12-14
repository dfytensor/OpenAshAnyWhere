# -*- coding: utf-8 -*-
"""make_bpb_set.py — 构造与分词器无关的对比集：从留出分片（part 010）等间隔取 N 篇文档，截到前 MAX_CHARS 个字符，
原样保存文本，并附上本项目的 token（OpenASHVoc）与 UTF-8 字节数。两个模型读同一段原文，各用自己的分词器，
指标 = 总 NLL / (总字节 × ln2)，即每字节比特数（BPB）。
输出：F:\\OpenASH_data\\bpb_set.jsonl，每行 {"text":..., "bytes":..., "ids":[...]}。运行环境：Windows .venv。"""
import json
import sys

import pyarrow.parquet as pq

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
sys.path.insert(0, r'F:\OpenASH2605')
from open_ash_voc import OpenASHVoc

SRC = r'F:\OpenASH_data\ultrafineweb_zh\ultrafineweb-zh-part-010-of-256.parquet'
OUT = r'F:\OpenASH_data\bpb_set.jsonl'
N, MAX_CHARS, MIN_CHARS = 512, 1500, 200

voc = OpenASHVoc(agent_voc_path=r'F:\OpenASH2605\open_ash_voc_agent.json')
pf = pq.ParquetFile(SRC)
texts = pf.read_row_group(3, columns=['content']).column('content').to_pylist()
cand = [t for t in texts if len(t) >= MIN_CHARS]
stride = max(1, len(cand) // N)
picked = cand[::stride][:N]
tot_b = tot_t = 0
with open(OUT, 'w', encoding='utf-8') as f:
    for t in picked:
        t = t[:MAX_CHARS]
        ids = voc.encode(t)
        tot_b += len(t.encode('utf-8'))
        tot_t += len(ids)
        f.write(json.dumps({'text': t, 'bytes': len(t.encode('utf-8')), 'ids': ids}, ensure_ascii=False) + '\n')
print('docs %d (of %d candidates in row group 3) | %d bytes | %d tokens (ours) | %.3f tokens/char | %.2f bytes/token' % (
    len(picked), len(cand), tot_b, tot_t, tot_t / max(1, tot_b) * 0, tot_b / max(1, tot_t)))
print('chars: mean %.0f | truncated at %d: %d' % (sum(len(t) for t in picked) / len(picked), MAX_CHARS, sum(1 for t in picked if len(t) == MAX_CHARS)))
