"""v3.1 长程能力测试：v3.0 pure-cummax vs v3.1 decay-max（各 2500 步 checkpoint）。

  A. 上下文长度扩展 PPL：L ∈ {64..2048}，长度越长信息越多，观察 loss 是否持续下降
     （>512 时位置编码 clamp(511) 饱和，属长度外推区）
  B. 远程复制召回：[prefix][span A][gap G][span A 重复]，度量"重复段 CE 相对新片段 CE 的下降"
     —— 直接探针远程信息在状态中的存活与利用，gap 即受控记忆距离
  C. 分位置 loss 曲线（L=384）：位置越靠后可用上下文越长，曲线斜率 = 上下文利用率
  D. v3.1 学习到的 γ 有效记忆长度（诊断：模型实际学到多长的衰减尺度）
"""
import json
import math
import os
import sys

sys.stdout.reconfigure(encoding='utf-8', errors='replace')

import torch
import torch.nn.functional as F

sys.path.insert(0, r'/mnt/f/OpenASH2605')
from open_ash_v3 import OpenASH_V3

DEV = 'cuda'
DATA = r'/mnt/f/OpenASH2605/minimind_data/pretrain_cached_1270238_384.pt'   # 与 big_* 训练同源，尾部 200k 为 held-out
CKPTS = {'v3.0 pure': (r'/mnt/f/OpenASH2605/minimind_v30_pure/v3_minimind.pt', False),
         'v3.1 decay': (r'/mnt/f/OpenASH2605/minimind_v31_decay/v3_minimind.pt', True)}
VOC, HID, HEADS, LAYERS = 23004, 768, 8, 12

torch.manual_seed(2024)
# 完整性门 + 快速加载（2026-11-29）：对实际加载的文件做整文件 SHA-256（失败即拒载），详见 fastdata.py
from fastdata import load_stream
from ckpt_guard import assert_zip_integrity   # 模型 checkpoint 的完整性门（load_model 使用；数据门在 fastdata 内）
stream = load_stream(DATA).cuda()
val_stream = stream[-200_000:]
print(f'val tokens: {val_stream.shape[0]:,}')

results = {}


def load_model(key):
    """按 key 构建并加载模型。支持 CKPTS 旧条目与全部 big_*/ab_*/scale_* 结果目录。"""
    import os
    torch.manual_seed(2024)
    m = None
    wrapper = False
    if key in CKPTS:
        path, ud = CKPTS[key]
        m = OpenASH_V3(VOC, HID, HEADS, LAYERS, max_seq_len=512, model_flag='train',
                       use_fused=True, use_decay=ud)
    else:
        path = os.path.join(key, 'model.pt')
        if not os.path.exists(path) and os.environ.get('CKPT_ROOT'):
            # 本地无此 checkpoint 时回退到 CKPT_ROOT（如 E: 盘上的新训练产物）
            _alt = os.path.join(os.environ['CKPT_ROOT'], key, 'model.pt')
            if os.path.exists(_alt):
                path = _alt
        # v4.2+ 全部 scale_* 变体：直接走 train_ab.build（训练配置的唯一真相源）。
        # 加载诊断：strict=False 但打印 missing/unexpected——配置漂移必须可见，不允许静默错探。
        from train_ab import build as tab_build
        ARCH_MAP = [('scale_v37_15k', 'v37'), ('scale_v42_15k', 'v42'),
                    ('scale_v43_15k', 'v43'), ('scale_v44_15k', 'v44'),
                    ('scale_v45_15k', 'v45'), ('scale_v47_15k', 'v47'),
                    ('scale_v48_15k', 'v48'), ('scale_v49_15k', 'v49'),
                    ('scale_v50_15k', 'v50'), ('scale_v52_15k', 'v52'),
                    ('scale_v53_15k', 'v53'), ('scale_v54_15k', 'v54'),
                    # 归档的误跑目录（见 REPORT §14 复盘）
                    ('scale_v52lite_15k', 'v48'), ('scale_v53onv48_15k', 'v48b'),
                    # full epoch 终局（v53r 前缀覆盖 r/r2 两代召回锚定版）
                    ('full_v53kr_40k', 'v53k'), ('full_v53e2_40k', 'v53e2'), ('full_v53d7_40k', 'v53d7'),
                    ('full_v53f1_40k', 'v53f1'), ('full_v53wr_40k', 'v53w'),
                    ('full_v53dm_40k', 'v53dm'), ('full_v53dm_v2_40k', 'v53dm'),
                    ('full_v53dme_80k', 'v53dme'), ('full_v53dmg_40k', 'v53dmg'),
                    ('full_v53dme_40k_t1024', 'v53dme'), ('full_v53dme_40k', 'v53dme'),
                    ('full_v53dms_40k', 'v53dms'), ('full_v53dms_80k', 'v53dms'),
                    # SCALE-终局（4 epoch 等 token 对局 + 3 epoch 中途点）
                    ('full_v53dms_120k', 'v53dms'), ('full_v53dms_160k', 'v53dms'),
                    # RECALL-终局（侧记忆做大）
                    ('full_v53dms8_120k', 'v53dms8'), ('full_v53dms8_160k', 'v53dms8'),
                    # RECALL-2 筛选（移位写入）
                    ('full_v53dsk_80k', 'v53dsk'), ('full_v53dmk_80k', 'v53dmk'),
                    # RECALL-4 筛选（合并移位写入）
                    ('full_v53dsb_80k', 'v53dsb'),
                    # RECALL-5 筛选（状态位置码本）
                    ('full_v53dmp_80k', 'v53dmp'),
                    # RECALL-3 终局（主记忆 MEM 头移位写入，4 epoch 等 token 对局 + 3 epoch 中途点）
                    ('full_v53dmk_120k', 'v53dmk'), ('full_v53dmk_160k', 'v53dmk'),
                     # NOPE-1（2026-12-07）：dmk 去掉输入端位置嵌入，80k
                     ('full_v53dmn_80k', 'v53dmn'),
                     # LEAN-1（2026-12-08）：精简版 dx（去掉 ① 衰减最大值通道与 aux 读出，主干换成 GDN 的形状），80k
                     ('full_v53dx_80k', 'v53dx'),
                     # LEAN-2（2026-12-08）：dx + 满秩词嵌入，80k
                     ('full_v53dy_80k', 'v53dy'),
                     # dyR（2026-12-11）：dy 的复现种子（arch v53dy，初始化种子 2025），80k
                     ('full_v53dy_s2_80k', 'v53dy'),
                     # dyi：dy + MEM 键里身份段占一半能量（arch v53dyi），80k
                     ('full_v53dyi_80k', 'v53dyi'),
                     ('full_v53dye3_80k', 'v53dye3'),
                     ('full_v53dye2_80k', 'v53dye2'),
                     ('full_v53dye_80k', 'v53dye'),
                     ('full_v53dy4_80k', 'v53dy4'),
                     # FAIR-1（2026-12-08）：公平配方对局（bs32、同数据顺序、160k 步）——OpenASH 一侧的候选
                     ('full_v53dy_160k', 'v53dy'), ('full_v53dx_160k', 'v53dx'), ('full_v53dmn_160k', 'v53dmn'),
                     # SM-1（2026-12-09）：侧记忆升级（v53dz）与其只缩 FFN 的对照臂（v53zc），80k
                     ('full_v53dz_80k', 'v53dz'), ('full_v53zc_80k', 'v53zc'),
                     # GM-1 / GM-2（2026-12-08/09）：官方 GDN 主干 + MEM 头旁路，160k。必须排在下面的 full_gdn 前缀分支之前
                     ('full_gdnm_160k', 'gdnm'), ('full_gdnm2_160k', 'gdnm2'), ('full_gdnm3_160k', 'gdnm3'),
                     ('full_v53dw_80k', 'v53dw'), ('full_v53zd_80k', 'v53zd'),
                     # GM-3R（2026-12-10）：GM-3 的复现种子（arch gdnm3，初始化种子 2025），160k
                     ('full_gdnm3_s2_160k', 'gdnm3'),
                     # GM-4（2026-12-11）：gdnm3 + MEM 键里身份段的能量占比 0.35（arch gdnm4），160k。同样必须排在下面的 full_gdn 前缀分支之前（没登记的键会被当成纯 GDN 加载）
                     ('full_gdnm4_160k', 'gdnm4'),
                     # GM-5（2026-12-12）：GDN 主干 + 带精确标签校验的双头 EST（arch gdnm5），160k。同样必须排在 full_gdn 前缀分支之前
                     ('full_gdnm5_160k', 'gdnm5'),
                     # GM-6（2026-12-13）：GDN 主干 + 输出端上下文与连击门控直通词表指针 EST-PTR（arch gdnm6），160k
                     ('full_gdnm6_s2_160k', 'gdnm6'),
                     ('full_gdnm6_160k', 'gdnm6'),
                    ('full_v53dml_40k', 'v53dml'), ('full_v53dmq_40k', 'v53dmq'),
                    ('full_v53dml_80k', 'v53dml'), ('full_v53dmq_80k', 'v53dmq'),
                    ('full_v53dmh_40k', 'v53dmh'), ('full_v53dmh_80k', 'v53dmh'),
                    # MEM 永久头消融（dms 的真实配方 + mem_heads=0）
                    ('full_v53dn_80k', 'v53dn'),
                    # 散布初始化去混淆（dme 的统一初值版）
                    ('full_v53dme_ns_40k', 'v53dme_ns'),
                    ('scale_v53dmep_15k', 'v53dmep'),
                    ('scale_v53dm_15k_v2', 'v53dm'),
                    ('scale_v53dm_15k', 'v53dm'), ('scale_v53w_15k', 'v53w'),
                    ('full_v53w', 'v53w'), ('full_v53r', 'v53'), ('full_v53_40k', 'v53'),
                    # MEM 永久组增量隔离
                    ('scale_v53m_15k', 'v53m')]
        arch = None
        for pre, a in ARCH_MAP:
            if key.startswith(pre):
                arch = a
                break
        if arch is None and (key.startswith('full_v53d') or key.startswith('scale_v53d')):
            # DMDA 系目录必须显式登记：前缀匹配不中会静默回落到下方的 v3 基础探针（错探）
            raise SystemExit(f'[bench] REFUSING: {key} looks like a DMDA-family checkpoint but has no ARCH_MAP entry')
        if arch is not None:
            torch.manual_seed(2024)
            m = tab_build(arch)
            assert_zip_integrity(path, key)
            sd = torch.load(path, map_location='cpu', weights_only=True)
            ret = m.load_state_dict(sd, strict=False)
            n_miss = len(ret.missing_keys)
            n_unexp = len(ret.unexpected_keys)
            n_par = sum(p.numel() for p in m.parameters())
            print(f'[load {key}] arch={arch} params={n_par:,} '
                  f'missing={n_miss} unexpected={n_unexp}')
            if n_miss or n_unexp:
                print(f'  !! CONFIG DRIFT: missing[:3]={ret.missing_keys[:3]} '
                      f'unexpected[:3]={ret.unexpected_keys[:3]}')
            m.eval()
            return m.cuda()
        # FLA 官方基线（wrapper 保存，键带 model. 前缀）
        if key.startswith('big_gdn') or key.startswith('scale_gdn') \
                or key.startswith('full_gdn'):
            from baseline_fla import build_gdn, FlaLMWrapper
            m = FlaLMWrapper(build_gdn())
            wrapper = True
        elif key.startswith('big_dn'):
            from baseline_fla import build_deltanet, FlaLMWrapper
            m = FlaLMWrapper(build_deltanet())
            wrapper = True
        elif key.startswith('big_tf') or key.startswith('ab_tf') or key.startswith('scale_tf') \
                or key.startswith('full_tf'):
            from baseline_tf import TransformerLM
            m = TransformerLM(VOC, HID, HEADS, 11, max_seq_len=2048)
            wrapper = True
        # v3 系（OpenASH_V3）
        else:
            ms = 2048
            backend = 'sum'
            beta_init = 0.0
            if key.startswith('big_v36') or key.startswith('scale_v36') \
                    or key.startswith('big_v36b1') or key.startswith('big_v37') \
                    or key.startswith('scale_v37') or key.startswith('full_v37'):
                backend = 'delta_fla'
            if key.endswith('b1'):
                beta_init = 4.0
            m = OpenASH_V3(VOC, HID, HEADS, LAYERS, max_seq_len=ms, model_flag='train',
                           use_fused=True, use_decay=True,
                           pre_norm=(key not in ('ab_v30', 'ab_v31', 'ab_v32')),
                           ffn_act='silu' if key not in ('ab_v30', 'ab_v31', 'ab_v32') else 'relu',
                           decay_init=(0.0001, 0.35) if key not in ('ab_v30', 'ab_v31') else (0.001, 0.15),
                           decay_v_std=0.04 if key not in ('ab_v30', 'ab_v31') else 0.0,
                           kv_channel=(key not in ('ab_v30', 'ab_v31', 'ab_v32')),
                           kv_decay=0.98,
                           kv_norm_keys=(key not in ('ab_v30', 'ab_v31', 'ab_v32', 'ab_v33')),
                           kv_beta=(key not in ('ab_v30', 'ab_v31', 'ab_v32', 'ab_v33')),
                           kv_delta=('v35d' in key),
                           kv_dim=(48 if key.startswith('big_v36') or key.startswith('scale_v36')
                                   or key.startswith('big_v36b1') or key.startswith('big_v37')
                                   or key.startswith('scale_v37') or key.startswith('full_v37') else None),
                           kv_backend=backend, kv_beta_init=beta_init, short_conv=('v37' in key))
    # 2026-11-30 修复：此处曾重新拼接 key 路径，丢掉了上面的 CKPT_ROOT 回退，导致放在 E: 盘的 GDN 基线
    #   （如 full_gdn_320k）无法加载（此前所有 GDN checkpoint 都在 F: 盘，bug 潜伏未暴露）。path 已含回退逻辑。
    _p = path
    assert_zip_integrity(_p, key)
    sd = torch.load(_p, map_location='cpu', weights_only=True)
    m.load_state_dict(sd)
    m.eval()
    return m.cuda()



@torch.no_grad()
def eval_len(m, L, n_win=512, bs=None):
    # 评估批随窗长缩放（2026-11-29）：L=2048 时 bs=32（6.5 万 token/批）在同场装 5 个模型时把显存顶到天花板，
    #   触发分配器"分配失败→释放→重试"风暴（实测约 40 s/批，为 L=1024 的 25 倍，功耗仅 100W）。
    #   只改变分批方式，不改变被评估的窗口集合；数值只有浮点舍入级差异。L ≤ 1024 保持 bs=32（与归档协议一致）。
    if bs is None:
        bs = 32 if L <= 1024 else max(2, (32 * 384) // L)
    n = min(n_win, (val_stream.shape[0] - 1) // (L + 1))
    stride = max(1, (val_stream.shape[0] - L - 1) // n)
    starts = torch.arange(0, n, device=DEV) * stride
    tot, cnt = 0.0, 0
    for s in range(0, n, bs):
        idx = starts[s:s + bs]
        win = torch.stack([val_stream[i:i + L + 1] for i in idx.tolist()])
        ids, tgt = win[:, :L], win[:, 1:]
        with torch.autocast('cuda', dtype=torch.bfloat16):
            loss, _ = m.forward_loss(ids, tgt, fused_ce=True)
        tot += loss.item() * ids.numel()
        cnt += ids.numel()
    ce = tot / cnt
    return ce, math.exp(min(ce, 20))


@torch.no_grad()
def per_token_ce(m, ids):
    """逐位置 CE，返回 (B, S-1) fp32。"""
    with torch.autocast('cuda', dtype=torch.bfloat16):
        logits, _ = m(ids)
    tgt = ids[:, 1:]
    lp = torch.log_softmax(logits[:, :-1].float(), dim=-1)
    ce = -lp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
    return ce


# ============================ Test A: 长度扩展 PPL ============================
print('\n===== A. 上下文长度扩展 PPL =====')
MODEL_KEYS = ['full_v53dsk_80k', 'full_v53dmk_80k', 'full_v53dms_80k', 'full_gdn_160k']
# RECALL-2 筛选（80k = 2 epochs）：移位写入两个变体 对 dms@80k（同协议对照）与 GDN@160k（等 token 对手）
if os.environ.get('BENCH_KEYS'):          # 链可按实际跑完的变体覆盖（逗号分隔），不必改源文件
    MODEL_KEYS = [k.strip() for k in os.environ['BENCH_KEYS'].split(',') if k.strip()]
    print('MODEL_KEYS overridden by BENCH_KEYS:', MODEL_KEYS)
models = {k: load_model(k) for k in MODEL_KEYS}
wrapper_keys = {k for k in MODEL_KEYS if not hasattr(models[k], 'decoder_layers')}
lengths = [64, 128, 256, 384, 512, 1024, 2048]
results['A_len_ppl'] = {}
hdr = 'L'.rjust(6) + ''.join(k.rjust(14) for k in models)
print(hdr)
for L in lengths:
    row = f'{str(L):>6}'
    for k, m in models.items():
        ce, ppl = eval_len(m, L)
        results['A_len_ppl'].setdefault(k, []).append((L, ce, ppl))
        row += f'  {ppl:9.2f}ppl'
    print(row)
print('（>512 为长度外推区：位置编码 clamp(511) 饱和，测 scan 状态本身的保持能力）')

# ==================== Test B: 远程复制召回（受控距离） ====================
print('\n===== B. 远程复制召回（重复 span CE 下降 = 召回强度） =====')
A_SPAN, PREFIX = 24, 64
gaps = [32, 64, 128, 256, 384]
BS, NBATCH = 16, 6
results['B_recall'] = {}
gen = torch.Generator(device='cpu').manual_seed(99)


@torch.no_grad()
def recall_ce(m, gap):
    """返回 (重复段 CE, 新片段 CE)：同批位置，tail 为重复 span vs 语料新片段。
    协议：生成器在函数内重置——每个模型测完全相同的 span 序列（严格配对，可跨模型比较）。"""
    gen = torch.Generator(device='cpu').manual_seed(99)
    seq_len = PREFIX + A_SPAN + gap + A_SPAN
    ce_r_sum, ce_f_sum, n = 0.0, 0.0, 0
    lo = PREFIX + A_SPAN + gap - 1          # A2 段在 targets 坐标的起点
    hi = PREFIX + 2 * A_SPAN + gap - 1
    for _ in range(NBATCH):
        starts = torch.randint(0, stream.shape[0] - seq_len - 1, (BS,), generator=gen)
        rep, fre = [], []
        for i in starts.tolist():
            pre = stream[i:i + PREFIX]
            A = stream[i + PREFIX:i + PREFIX + A_SPAN]
            gap_tok = stream[i + PREFIX + A_SPAN:i + PREFIX + A_SPAN + gap]
            j = torch.randint(0, stream.shape[0] - A_SPAN - 1, (1,), generator=gen).item()
            rep.append(torch.cat([pre, A, gap_tok, A]))
            fre.append(torch.cat([pre, A, gap_tok, stream[j:j + A_SPAN]]))
        ce_r_sum += per_token_ce(m, torch.stack(rep).cuda())[:, lo:hi].sum().item()
        ce_f_sum += per_token_ce(m, torch.stack(fre).cuda())[:, lo:hi].sum().item()
        n += BS * (hi - lo)
    return ce_r_sum / n, ce_f_sum / n


for gap in gaps:
    row = f'gap={gap:>4}'
    results['B_recall'][gap] = {}
    for k, m in models.items():
        ce_r, ce_f = recall_ce(m, gap)
        gain = ce_f - ce_r
        results['B_recall'][gap][k] = (ce_r, ce_f, gain)
        row += f'  {k}: rep {ce_r:5.2f} / fresh {ce_f:5.2f} → gain {gain:+5.2f}'
    print(row)

# ==================== Test C: 分位置 loss 曲线 ====================
print('\n===== C. 分位置 loss（L=384，8 桶）—— 上下文利用曲线 =====')
L = 384
nb = 8
results['C_pos'] = {}
for k, m in models.items():
    n = min(256, (val_stream.shape[0] - 1) // (L + 1))
    stride = max(1, (val_stream.shape[0] - L - 1) // n)
    starts = (torch.arange(0, n) * stride).tolist()
    buckets = [[] for _ in range(nb)]
    for s in range(0, n, 16):
        idx = starts[s:s + 16]
        win = torch.stack([val_stream[i:i + L + 1] for i in idx]).cuda()
        ce = per_token_ce(m, win)
        blen = ce.shape[1] // nb
        for b in range(nb):
            lo, hi = b * blen, (b + 1) * blen if b < nb - 1 else ce.shape[1]
            buckets[b].append(ce[:, lo:hi].mean().item())
    results['C_pos'][k] = [sum(b) / len(b) for b in buckets]
    print(f'{k}: ' + ' '.join(f'{x:5.2f}' for x in results['C_pos'][k]))

# ============ Test D: v3 学习到的 γ 有效记忆长度 ============
print('\n===== D. γ 有效记忆长度（真实语料统计） =====')
results['D_gamma'] = {}
for k in [key for key in MODEL_KEYS if key not in wrapper_keys]:
    m = models[k]
    ids = stream[:8192].view(1, -1)
    horizons = []
    with torch.no_grad():
        for li, layer in enumerate(m.decoder_layers):
            att = layer.self_attention_linear
            DH, H = att.d_head, att.heads
            c_raw = att.state_em(ids)
            if att.state_proj is not None:
                c_raw = att.state_proj(c_raw)
            c = c_raw.view(1, -1, DH, H).permute(0, 2, 1, 3) * att.em_scale
            if getattr(att, 'decay_v', None) is None:
                # v5.3DX：精简版没有 ① 衰减最大值通道，没有 γ 可统计
                horizons.append(None)
                print(f'  {k} layer {li:2d}: （精简版，无衰减最大值通道）')
                continue
            v = att.decay_v.view(DH, H)
            b = att.decay_b.view(DH, H)
            gam = torch.exp(-F.softplus(c * v.view(1, DH, 1, H) + b.view(1, DH, 1, H)))
            gm = gam.mean().item()
            gq = torch.quantile(gam.flatten().float(),
                                torch.tensor([0.1, 0.5, 0.9], device=DEV))
            hor = (math.log(0.5) / math.log(max(gm, 1e-6))) if gm < 1 else float('inf')
            horizons.append((gm, hor))
            print(f'  {k} layer {li:2d}: gamma_mean={gm:.4f}  '
                  f'q10/50/90={gq[0]:.3f}/{gq[1]:.3f}/{gq[2]:.3f}  半衰期≈{hor:7.1f} tok')
    results['D_gamma'][k] = horizons

with open(r'/mnt/f/OpenASH2605/longrange_results.json', 'w', encoding='utf-8') as f:
    json.dump(results, f, ensure_ascii=False, indent=1)
print('\n结果已存 longrange_results.json')
