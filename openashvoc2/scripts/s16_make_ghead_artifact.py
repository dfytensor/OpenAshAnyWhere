# -*- coding: utf-8 -*-
"""s16_make_ghead_artifact.py — 用 s15 做好的头部（data/bpb/heads/<profile>_<recipe>.json）生成一个 ghead 产物。

ghead 产物 = 基产物（默认 u16_ml）的全部文件，只换 head.json，并在 meta.json 里加 encode="ghead" 与 DP 代价参数：
编码不再分词、不查尾部词典，而是整段文本上的全局 DP（openashvoc2/tokenizer.py 的 _encode_global），
不在头部的字符仍走原来的单字兜底（数位码），decode、special id、数位码布局都不变。

    .venv\\Scripts\\python.exe -X utf8 scripts\\s16_make_ghead_artifact.py --base u16_ml --recipe poolcyr12k --name u16_ml_dp --rank-pen 2.0

自检：加载、bpb_set 与各留出集样本的无损回灌、与实验编码器（s13_exp_tokenizer 的 ghead:<...>:rp<...>）逐 id 一致，
结果写到 artifacts/build_report_ghead_<name>.json。"""
import argparse
import json
import os
import shutil
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from openashvoc2 import corpus as C  # noqa: E402
from openashvoc2.tokenizer import ARTIFACT_FILES, OpenASHVoc2  # noqa: E402


def sample_texts():
    """自检用的文本：几条人工串 + 评测集（bpbset 若干篇 + 各留出集前 2 篇；bpb_set.jsonl 不在仓库里，缺了就只留后一部分）。"""
    texts = ['', 'Hello World! This Is A Text?', '如果您需要帮助，可以根据需要选择。', 'COVID-19 pandemic iPhone15ProMax 2024-01-01T12:30:00Z',
             '閃電炮 𠀀 😀', 'Линкольн resides в Вашингтоне, 近地小行星 2024 YR4']
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    try:
        import s10a_bpb_data as S10A
        for g, docs in S10A.eval_groups():
            texts.extend(docs[:8] if g == 'bpbset' else docs[:2])
    except Exception as e:  # noqa: BLE001
        print('note: eval groups unavailable (%r), self-check on synthetic strings only' % (e,), flush=True)
    return texts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', default='u16_ml')
    ap.add_argument('--recipe', required=True, help='data/bpb/heads/<base>_<recipe>.json')
    ap.add_argument('--name', required=True, help='新产物目录名 artifacts/<name>')
    ap.add_argument('--rank-pen', type=float, default=2.0)
    ap.add_argument('--max-piece', type=int, default=20)
    ap.add_argument('--char-cost', type=float, default=2.5)
    a = ap.parse_args()
    src = os.path.join(C.ARTIFACTS, a.base)
    dst = os.path.join(C.ARTIFACTS, a.name)
    hp = os.path.join(C.DATA, 'bpb', 'heads', '%s_%s.json' % (a.base, a.recipe))
    obj = json.load(open(hp, encoding='utf-8'))
    head = obj['head'] if isinstance(obj, dict) else obj
    info = obj.get('info', {}) if isinstance(obj, dict) else {}
    meta = json.load(open(os.path.join(src, 'meta.json'), encoding='utf-8'))
    special = json.load(open(os.path.join(src, 'special.json'), encoding='utf-8'))
    S, H = len(special), int(meta['H'])
    assert len(head) == H and len(set(head)) == H, 'head 长度/重复: %d vs H=%d' % (len(head), H)
    if os.path.isdir(dst):
        shutil.rmtree(dst)
    os.makedirs(dst)
    for f in ARTIFACT_FILES:
        if f in ('meta.json', 'head.json'):
            continue
        shutil.copy2(os.path.join(src, f), os.path.join(dst, f))
    json.dump(head, open(os.path.join(dst, 'head.json'), 'w', encoding='utf-8'), ensure_ascii=False)
    meta.update({'encode': 'ghead', 'rank_pen': a.rank_pen, 'max_piece': a.max_piece, 'char_cost': a.char_cost,
                 'label': '%s (ghead: %s head %s, global DP rp=%g)' % (a.name, a.base, a.recipe, a.rank_pen),
                 'ghead': {'base_profile': a.base, 'head_file': os.path.relpath(hp, os.path.dirname(C.ARTIFACTS)), 'head_info': info}})
    json.dump(meta, open(os.path.join(dst, 'meta.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    # ---- 自检
    t0 = time.time()
    voc = OpenASHVoc2(dst)
    load_s = time.time() - t0
    assert voc.ghead and voc.S == S and voc.H == H and voc.vocab_size == int(meta['V'])
    import s13_exp_tokenizer
    exp, _ = s13_exp_tokenizer.load('exp:%s:ghead:%s:rp%g' % (a.base, a.recipe, a.rank_pen))
    texts = sample_texts()
    tok = byt = bad = same = 0
    t0 = time.time()
    for t in texts:
        ids = voc.encode(t)
        bad += int(voc.decode(ids) != t)
        same += int(ids == exp.encode(t))
        tok += len(ids)
        byt += len(t.encode('utf-8'))
    enc_s = time.time() - t0
    rep = {'name': a.name, 'base': a.base, 'head_recipe': a.recipe, 'head_info': info, 'rank_pen': a.rank_pen,
           'max_piece': a.max_piece, 'char_cost': a.char_cost, 'stats': voc.stats(),
           'selfcheck': {'texts': len(texts), 'lossless_bad': bad, 'same_as_exp_encoder': same,
                         'bytes_per_token_sample': byt / max(1, tok), 'encode_chars_per_s': sum(len(t) for t in texts) / max(1e-9, enc_s),
                         'load_s': round(load_s, 2)},
           'files': {f: os.path.getsize(os.path.join(dst, f)) for f in ARTIFACT_FILES}}
    json.dump(rep, open(os.path.join(C.ARTIFACTS, 'build_report_ghead_%s.json' % a.name), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print('wrote %s | load %.1fs | self-check: %d texts, lossless bad %d, same as exp encoder %d/%d | %.3f bytes/token on samples | %.0fk chars/s' % (
        dst, load_s, len(texts), bad, same, len(texts), byt / max(1, tok), rep['selfcheck']['encode_chars_per_s'] / 1e3), flush=True)
    assert bad == 0 and same == len(texts), 'self-check failed'


if __name__ == '__main__':
    main()
