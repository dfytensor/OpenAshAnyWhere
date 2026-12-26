# -*- coding: utf-8 -*-
"""eval_bpb.py — 与分词器无关的基座模型对比：同一批留出原文（make_bpb_set.py 的 jsonl）上，
各模型用自己的分词器算总 NLL，除以同一段原文的 UTF-8 字节数 → 每字节比特数 BPB = ΣNLL / (Σbytes · ln2)。
用法（WSL 训练环境）：
  wsl_venv/bin/python eval_bpb.py --ours full_gdnm6_160k gdnm6 --ours E:/.../model_step100000.pt gdnm6 --minicpm /mnt/f/OpenASH_data/models/MiniCPM5-1B-Base
我们的检查点：train_ab.build(arch) + state_dict；bf16 autocast，与训练 / 评测同口径。
MiniCPM：transformers 的 AutoModelForCausalLM（bf16），逐篇前向，按其分词器的默认规则加特殊 token。"""
import argparse
import json
import math
import os
import sys

import torch

sys.path.insert(0, '/mnt/f/OpenASH2605')
sys.stdout.reconfigure(encoding='utf-8', errors='replace')


def nll_from_logits(logits, ids):
    lg = torch.log_softmax(logits[0, :-1].float(), dim=-1)
    tgt = ids[0, 1:]
    return -lg.gather(-1, tgt[:, None]).sum().item(), int(tgt.numel())


def _eval_model(m, docs):
    m.eval()
    AC = torch.autocast('cuda', dtype=torch.bfloat16)
    tot_nll = 0.0
    tot_tok = 0
    with torch.no_grad():
        for d in docs:
            ids = torch.tensor([d['ids']], dtype=torch.long, device='cuda')
            with AC:
                lg, _ = m(ids)
            nll, nt = nll_from_logits(lg, ids)
            tot_nll += nll
            tot_tok += nt
    return tot_nll, tot_tok


def eval_ours(path, arch, docs):
    from train_ab import build
    torch.manual_seed(2024)
    m = build(arch).cuda()
    sd = torch.load(path, map_location='cpu', weights_only=True)
    m.load_state_dict(sd, strict=True)
    tot_nll, tot_tok = _eval_model(m, docs)
    del m
    torch.cuda.empty_cache()
    return tot_nll, tot_tok


def eval_ufw_dir(out_dir, docs):
    """按 train_ufw.py 的 log.jsonl 自动重建模型（gm6 / pkm / cm3 / sest）并加载 model.pt + 稀疏表权重。"""
    recs = [json.loads(l_) for l_ in open(os.path.join(out_dir, 'log.jsonl'), encoding='utf-8') if l_.strip()]
    mdl = next(r for r in recs if r.get('msg') == 'model')
    kind = mdl['model']
    if kind == 'gm6' and (mdl.get('ffn_inter') or int(mdl.get('num_layers') or 5) != 5 or int(mdl.get('vocab_size') or 0)):
        from train_dense_ctrl import DenseCtrl
        m = DenseCtrl(int(mdl.get('ffn_inter') or 2016), layers=int(mdl.get('num_layers') or 5),
                      vocab_size=(int(mdl.get('vocab_size') or 0) or None)).cuda()   # 正对照 / 骨干缩放 / 换分词器参照
    elif kind == 'gm6':
        from baseline_gdn_mem import FlaMemWrapper, build_gdn_ptr
        m = FlaMemWrapper(build_gdn_ptr()).cuda()
    elif kind == 'pkm':
        from spm import GDNPKMWrapper
        cfg = mdl['pkm_cfg']
        m = GDNPKMWrapper(layers=tuple(cfg['layers']), n_side=cfg['n_side'], d_half=cfg['d_half'],
                          d_v=cfg['d_v'], k=cfg['k'], shrink_ffn=cfg['shrink_ffn'], device='cuda',
                          num_layers=int(cfg.get('num_layers') or 5),
                          opt_dtype=str(cfg.get('opt_dtype') or 'fp32'),                 # 行布局依赖矩的精度：与训练时一致
                          table_kind=str(cfg.get('table_kind') or 'gpu'), table_dir=(cfg.get('table_dir') or None)).cuda()
        fin = os.path.join(out_dir, 'pkm_tables_final.json')
        if getattr(m.mems[0].table, 'persist', '') == 'snapshot':      # 快照式表：从训练结束时的 final 快照恢复终态
            metas = json.load(open(fin, encoding='utf-8'))
            for n_, mem in enumerate(m.mems):
                mem.table.load_state(metas[str(n_)])
        else:
            tb_p = os.path.join(out_dir, 'pkm_tables.pt')
            tb = torch.load(tb_p, map_location='cpu', weights_only=True)
            with torch.no_grad():
                for n_, mem in enumerate(m.mems):
                    mem.table.V.copy_(tb[str(n_)].to(device='cuda', dtype=mem.table.V.dtype))
    elif kind == 'cm3':
        from cm_moe_v3 import GDNCMMoEV3Wrapper
        m = GDNCMMoEV3Wrapper(num_experts=mdl['num_experts'], shared_inter=1024, expert_inter=1024).cuda()
    elif kind == 'sest':
        from gdn_sest import GDNSESTWrapper
        m = GDNSESTWrapper(sest_rows=mdl['sest_rows'], row_dim=128, inject_layer=1,
                           shrink_ffn=int(mdl.get('sest_shrink') or 0)).cuda()
        st = torch.load(os.path.join(out_dir, 'resume.pt'), map_location='cpu', weights_only=True)
        m.sest_table.weight.copy_(st['sest_table'][0])
    else:
        raise ValueError('unknown ufw model: %s' % kind)
    sd = torch.load(os.path.join(out_dir, 'model.pt'), map_location='cpu', weights_only=True)
    m.load_state_dict(sd, strict=True)
    tot_nll, tot_tok = _eval_model(m, docs)
    del m
    torch.cuda.empty_cache()
    return tot_nll, tot_tok, kind


def eval_minicpm(dir_, docs):
    import transformers
    tok = transformers.AutoTokenizer.from_pretrained(dir_)
    m = transformers.AutoModelForCausalLM.from_pretrained(dir_, torch_dtype=torch.bfloat16).cuda().eval()
    cfg = m.config
    tot_nll = 0.0
    tot_tok = 0
    with torch.no_grad():
        for d in docs:
            enc = tok(d['text'], return_tensors='pt')
            ids = enc['input_ids'].cuda()
            if ids.shape[1] < 2:
                continue
            lg = m(input_ids=ids).logits
            nll, nt = nll_from_logits(lg, ids)
            tot_nll += nll
            tot_tok += nt
    info = 'transformers %s | %s | L=%d H=%d | vocab %d | bos %s | tokens for this set %d' % (
        transformers.__version__, cfg.model_type, cfg.num_hidden_layers, cfg.hidden_size, len(tok),
        tok.bos_token_id, tot_tok)
    del m
    torch.cuda.empty_cache()
    return tot_nll, tot_tok, info


def _peek_vocab(d):
    """某条 UFW 运行用的词表大小（log.jsonl 的 model 记录；旧运行没有这个字段 = 初代 23,004）。"""
    p = os.path.join(d, 'log.jsonl')
    if not os.path.exists(p):
        return 23004
    for l_ in open(p, encoding='utf-8'):
        if l_.strip():
            r = json.loads(l_)
            if r.get('msg') == 'model':
                return int(r.get('vocab_size') or 23004)
    return 23004


# 词表大小 → 用同一批留出原文、按该分词器切好的 BPB 集（文本与字节数完全相同，只有 ids 不同）
BPB_SETS = {23004: '/mnt/f/OpenASH_data/bpb_set.jsonl', 65536: '/mnt/f/OpenASH_data/bpb_set_v2.jsonl'}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ours', nargs=2, action='append', default=[], metavar=('CKPT', 'ARCH'))
    ap.add_argument('--ufw_dir', action='append', default=[], metavar='DIR')
    ap.add_argument('--minicpm', default='')
    ap.add_argument('--set', default='', help='BPB set jsonl (default: chosen from the evaluated runs\' vocab sizes)')
    ap.add_argument('--out', default='bpb_eval')
    a = ap.parse_args()
    if not a.set:
        vocabs = {_peek_vocab(d) for d in a.ufw_dir} or {23004}
        assert len(vocabs) == 1, 'evaluated runs use different vocab sizes: %s' % sorted(vocabs)
        v = vocabs.pop()
        assert v in BPB_SETS, 'no BPB set registered for vocab size %d' % v
        a.set = BPB_SETS[v]
    docs = [json.loads(l_) for l_ in open(a.set, encoding='utf-8')]
    tot_b = sum(d['bytes'] for d in docs)
    lines = ['BPB set: %d docs | %d bytes | %d tokens with our tokenizer' % (len(docs), tot_b, sum(len(d['ids']) for d in docs))]
    res = {}
    for ck, arch in a.ours:
        nll, nt = eval_ours(ck, arch, docs)
        res[ck] = {'nll': nll, 'tokens': nt, 'bpb': nll / (tot_b * math.log(2)), 'nats_per_token': nll / nt}
        lines.append('%-58s tokens %7d | nats/token %.4f | BPB %.4f' % (ck[-58:], nt, nll / nt, nll / (tot_b * math.log(2))))
    for udir in a.ufw_dir:
        nll, nt, kind = eval_ufw_dir(udir, docs)
        tag = '%s (%s)' % (os.path.basename(udir.rstrip('/\\')), kind)
        res[tag] = {'dir': udir, 'model': kind, 'nll': nll, 'tokens': nt, 'bpb': nll / (tot_b * math.log(2)), 'nats_per_token': nll / nt}
        lines.append('%-58s tokens %7d | nats/token %.4f | BPB %.4f' % (tag[-58:], nt, nll / nt, nll / (tot_b * math.log(2))))
    if a.minicpm:
        nll, nt, info = eval_minicpm(a.minicpm, docs)
        res['MiniCPM5-1B-Base'] = {'nll': nll, 'tokens': nt, 'bpb': nll / (tot_b * math.log(2)), 'nats_per_token': nll / nt, 'info': info}
        lines.append(info)
        lines.append('%-58s tokens %7d | nats/token %.4f | BPB %.4f' % ('MiniCPM5-1B-Base', nt, nll / nt, nll / (tot_b * math.log(2))))
    txt = '\n'.join(lines)
    print(txt)
    open(a.out + '.out', 'w', encoding='utf-8').write(txt + '\n')
    json.dump(res, open(a.out + '.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()
