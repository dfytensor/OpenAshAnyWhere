# -*- coding: utf-8 -*-
"""eval_bpb_ref.py — 公开参照模型在同一批留出原文上的 BPB（与分词器无关；口径与 eval_bpb.py 里的 MiniCPM 评测一致）。
BPB = 总 NLL / (总字节 × ln 2)：每个模型用自己的分词器编码同一批文本（按其分词器的默认规则加特殊 token）。
用法：
  python eval_bpb_ref.py --ref NAME=/path/to/model_dir [--ref ...] [--set /mnt/f/OpenASH_data/bpb_set.jsonl]
                         [--out_dir /mnt/e/OpenASH_loom/bpb_refs] [--cpu] [--threads 12]
默认 GPU bf16；--cpu 时用 fp32 在 CPU 上算（GPU 被长跑占用时用）。每个模型的结果写 <out_dir>/<NAME>.json 与 .out。"""
import argparse
import json
import math
import os
import sys
import time

import torch

sys.stdout.reconfigure(encoding='utf-8', errors='replace')


def eval_ref(name, dir_, docs, tot_b, device, dtype):
    import transformers
    t0 = time.time()
    tok = transformers.AutoTokenizer.from_pretrained(dir_)
    model = transformers.AutoModelForCausalLM.from_pretrained(dir_, dtype=dtype).to(device).eval()
    cfg = model.config
    tot_nll, tot_tok, n_docs = 0.0, 0, 0
    with torch.inference_mode():
        for i, d in enumerate(docs):
            ids = tok(d['text'], return_tensors='pt')['input_ids'].to(device)
            if ids.shape[1] < 2:
                continue
            lg = model(input_ids=ids).logits[0, :-1].float()
            tgt = ids[0, 1:]
            for s in range(0, lg.shape[0], 256):
                lps = torch.log_softmax(lg[s:s + 256], dim=-1)
                tot_nll += -lps.gather(-1, tgt[s:s + 256, None]).sum().item()
            tot_tok += int(tgt.numel())
            n_docs += 1
            if (i + 1) % 128 == 0:
                print('  %s: %d / %d docs | running BPB %.4f | %.0f s' % (name, i + 1, len(docs), tot_nll / (sum(d['bytes'] for d in docs[:i + 1]) * math.log(2)),
                                                                      time.time() - t0), flush=True)
    del model
    info = '%s | L=%s H=%s | vocab %s | transformers %s' % (cfg.model_type, getattr(cfg, 'num_hidden_layers', '?'),
                                                           getattr(cfg, 'hidden_size', '?'), len(tok), transformers.__version__)
    return {'name': name, 'dir': dir_, 'docs': n_docs, 'bytes': tot_b, 'tokens': tot_tok, 'nll': tot_nll,
            'bytes_per_token': tot_b / max(1, tot_tok), 'nats_per_token': tot_nll / max(1, tot_tok),
            'bpb': tot_nll / (tot_b * math.log(2)), 'info': info, 'device': str(device), 'dtype': str(dtype),
            'seconds': round(time.time() - t0, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ref', action='append', default=[], metavar='NAME=DIR')
    ap.add_argument('--set', default='/mnt/f/OpenASH_data/bpb_set.jsonl')
    ap.add_argument('--out_dir', default='/mnt/e/OpenASH_loom/bpb_refs')
    ap.add_argument('--cpu', action='store_true')
    ap.add_argument('--threads', type=int, default=12)
    a = ap.parse_args()
    assert a.ref, 'give at least one --ref NAME=DIR'
    if a.cpu:
        torch.set_num_threads(a.threads)
        device, dtype = torch.device('cpu'), torch.float32
    else:
        device, dtype = torch.device('cuda'), torch.bfloat16
    docs = [json.loads(l_) for l_ in open(a.set, encoding='utf-8')]
    tot_b = sum(d['bytes'] for d in docs)
    os.makedirs(a.out_dir, exist_ok=True)
    for r in a.ref:
        name, dir_ = r.split('=', 1)
        res = eval_ref(name, dir_, docs, tot_b, device, dtype)
        line = '%-22s docs %d | tokens %7d | bytes/token %.3f | nats/token %.4f | BPB %.4f | %.0f s | %s' % (
            name, res['docs'], res['tokens'], res['bytes_per_token'], res['nats_per_token'], res['bpb'], res['seconds'], res['info'])
        print(line, flush=True)
        json.dump(res, open(os.path.join(a.out_dir, name + '.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
        open(os.path.join(a.out_dir, name + '.out'), 'w', encoding='utf-8').write('BPB set: %d docs | %d bytes\n%s\n' % (len(docs), tot_b, line))


if __name__ == '__main__':
    main()
