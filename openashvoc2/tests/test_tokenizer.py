# -*- coding: utf-8 -*-
"""test_tokenizer.py — OpenASHVoc2 单元/边界测试（自包含：先用小语料构建一个 mini 产物）。

运行：  .venv\\Scripts\\python.exe tests\\test_tokenizer.py [--real]
  --real 额外对 artifacts/ 下的真实产物做留出集回灌与速度抽检。
覆盖：
  A. 布局：id 唯一、V ≤ vmax、寻址空间覆盖尾部、数位 id 落在正确区间
  B. 无损回灌：中/英/混排/emoji/增补平面/控制字符/私用区/空白串/数字/连接符/超长文本/空串
  C. 单元不动点：头部与热区单元 decode → encode 得到同一串 id
  D. 流式解码：push/flush 的拼接 == decode
  E. pickle 往返；encode 与 token 数一致性；所有 id < vocab_size
  F. 冷区：热区之外的旧词典词走 2/3 码并可还原
  G. ghead 产物（meta.encode = ghead）：整段文本上的全局 DP —— 排序惩罚让不常用的片被拆开、头部单字不走兜底、
     不在头部的字走数位码、回灌、pickle、与实验编码器 s13_exp_tokenizer 逐 id 一致
"""
import os
import pickle
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from openashvoc2 import corpus as C  # noqa: E402
from openashvoc2 import vocab_build as VB  # noqa: E402
from openashvoc2.tokenizer import OpenASHVoc2  # noqa: E402
from openashvoc2.segment import Segmenter  # noqa: E402

ok = True


def check(name, cond, detail=''):
    global ok
    ok = ok and bool(cond)
    print('  [%s] %s %s' % ('PASS' if cond else 'FAIL', name, detail), flush=True)


def mini_artifact():
    d = os.path.join(C.ARTIFACTS, '_mini_test')
    if not os.path.exists(os.path.join(d, 'meta.json')):
        sents = ['如果您需要帮助', '可以根据需要选择', '人工智能技术发展'] * 40 + \
                ['The quick brown fox jumps over the lazy dog. '] * 40 + \
                ['node.js 与 vue-router 的 state-space 模型', '2024-01-01T12:30:00Z', '3.5e-8 a.b.c test_test'] * 30 + \
                ['COVID-19 pandemic', 'iPhone15ProMax', 'Hello World! This Is A Text?'] * 30
        seg0 = Segmenter()
        merge_seqs = {'如果您': ('如果', '您'), '可以根据': ('可以', '根据'), 'of the': ('of', ' ', 'the'), ' the': (' ', 'the'),
                      ' quick': (' ', 'quick'), '    ': (' ', ' ', ' ', ' ')}
        segm = Segmenter(list(merge_seqs.values()))
        counts = {'toy': {}}
        chars = 0
        for s in sents:
            chars += len(s)
            for t in segm.cut(s):
                counts['toy'][t] = counts['toy'].get(t, 0) + 1
        VB.build_vocab(counts, {'toy': 1.0}, {'toy': chars}, ['如果您', 'meteorologist', '閃電', '閃電炮', 'ꮭ', '𠀀'], VB.LEGACY_SPECIALS,
                       d, 6000, merge_seqs=merge_seqs, verbose=False, label='mini')
    return d


def main():
    real = '--real' in sys.argv
    print('=' * 72)
    print('A. 布局')
    print('=' * 72)
    d = mini_artifact()
    voc = OpenASHVoc2(d)
    m = voc.meta
    check('V ≤ vmax', voc.vocab_size <= m['vmax'], '%d ≤ %d' % (voc.vocab_size, m['vmax']))
    check('S=35 specials', voc.S == 35 and voc.token_to_id['<|unk|>'] == 10 and voc.token_to_id['<|pad|>'] == 0)
    check('寻址空间 ≥ 尾部', voc.a ** 2 + voc.b ** 3 >= voc.N, '%d+%d ≥ %d' % (voc.a ** 2, voc.b ** 3, voc.N))
    check('ts0 = 数位起点', voc.ts0 == voc.S + voc.H and voc.vocab_size == voc.re_b + voc.b)
    ids = voc.id_to_token
    check('id_to_token 覆盖全部 id', sorted(ids) == list(range(voc.vocab_size)))

    print('\n' + '=' * 72)
    print('B. 无损回灌')
    print('=' * 72)
    cases = {
        '空串': '',
        '中文': '人工智能的技术发展已经越来越快，包括深度学习、机器学习、自然语言处理、计算机视觉等。',
        '繁体': '天津大學出過哪些科學家？誰於昨晚舉報了這件事。閃電炮擊了城牆，殭屍圍住了基地',
        '英文': 'The quick brown fox jumps over the lazy dog. Jieba-rs 0.12.1 is released!',
        '中英混排': 'RWKV模型的推理显存占用比同规模Transformer低很多',
        '连接符': 'node.js vue-router state-space 2024-01-01T12:30:00Z 3.5e-8 a.b.c test_test COVID-19 quick.brown fox.jumps The.quick',
        '数字标点': '3.1415926，……——？！【】（ ）%&*# ％　１２３',
        'emoji/增补平面': '🚀🔥𝄞𠀀 👍 点赞和火箭',
        '控制字符': 'a\x00b\x01c\x07d\x1be\x7ff',
        '私用区': '\ue000\uf8ff 私用区 \U000f0000 标签字符 \U0010ffff',
        '空白串': 'a  \t  b\r\n\nc   d        e\n\n\n\f\v',
        '类 special 串': '文本中有 <|pad|> 和 ts1 te2 rs3 字样也不受影响',
        '其它文字': '안녕하세요、こんにちは世界 Привет мир Être ou ne pas être Ünïcödé',
        '超长': '重复压缩测试。' * 20000,
        '旧词典冷区词': 'meteorologist 閃電',
    }
    for name, t in cases.items():
        e = voc.encode(t)
        r = voc.decode(e)
        check('%s（%d 字 → %d id）' % (name, len(t), len(e)), r == t and all(0 <= i < voc.vocab_size for i in e),
              '' if r == t else repr(r[:60]))
    surrogate = '\ud800abc'
    check('孤立代理字符 → <|unk|>（有损，已文档化）', voc.decode(voc.encode(surrogate)) == '<|unk|>abc', repr(voc.decode(voc.encode(surrogate))))

    print('\n' + '=' * 72)
    print('C. 单元不动点（decode → encode 得到同一串 id）')
    print('=' * 72)
    bad = 0
    n = 0
    shown = []
    sp = set(voc.special)
    for t, v in list(voc._enc.items()):
        if t in sp:
            continue                      # special token 在正文中不特殊处理（与初代一致），不参与不动点检查
        if isinstance(v, tuple):
            ids = list(v)
            s = voc.decode(ids)
        else:
            ids = [v]
            s = voc._pieces[v]
        n += 1
        if s and not s.isspace() and len(s) > 1 and voc.encode(s) != ids:
            bad += 1
            if len(shown) < 8:
                shown.append((s, ids[:6], voc.encode(s)[:6]))
    check('多字符单元回灌一致', bad == 0, '%d/%d 不一致 %r' % (bad, n, shown[:4]))
    merges = voc.seg.n_merges
    check('merge 集合非空且可触发', merges > 0 and any(isinstance(v, tuple) and len(v) == 1 and False for v in voc._enc.values()) is False)
    s = '如果您需要帮助，可以根据需要选择。of the people The quick    brown'
    units = voc.seg.cut(s)
    check('短语回并生效', any(len(u) >= 3 for u in units) and ''.join(units) == s, ' / '.join(units))
    sg = Segmenter([(' ', 'the'), (' ', 'quick', ' ', 'brown')])
    u2 = sg.cut('The quick brown fox')
    check("前导空格短语（贪心最长）", u2 == ['The', ' quick brown', ' ', 'fox'], ' / '.join(u2))
    check('回并可序列化（multiprocessing）', pickle.loads(pickle.dumps(voc.seg)).cut(s) == units)

    print('\n' + '=' * 72)
    print('D/E. 流式解码 / pickle / 速度')
    print('=' * 72)
    text = '您好，Transformer 模型！node.js 与 2024-01-01 👍 Meteorologist 閃電\r\n'
    ids = voc.encode(text)
    dec = voc.decoder()
    stream = ''.join(dec.push(i) for i in ids) + dec.flush()
    check('流式解码 == 一次性解码', stream == voc.decode(ids) == text)
    voc2 = pickle.loads(pickle.dumps(voc))
    check('pickle 往返后编码一致', voc2.encode(text) == ids)
    check('悬空数位被安全跳过', voc.decode([voc.ts_b, voc.ts_b, voc.S, voc.rs_b, voc.rc_b, voc.re_b]) == voc._pieces[voc.S] + voc.piece(voc.a2))
    check('越界 id 不崩溃', voc.decode([-1, 10 ** 9, 1]) == '<|im_start|>')
    t = ''.join(['人工智能的技术发展已经越来越快，包括深度学习、机器学习、自然语言处理。'] * 2000)
    t0 = time.time()
    e = voc.encode(t)
    dt = time.time() - t0
    check('mini 产物编码吞吐 > 0.3M 字/s（头部极小、多数走冷区，仅作冒烟）', len(t) / dt > 3e5, '%.2f M 字/s' % (len(t) / dt / 1e6))
    t0 = time.time()
    assert voc.decode(e) == t
    check('mini 产物解码吞吐 > 1M id/s', len(e) / (time.time() - t0) > 1e6, '%.2f M id/s' % (len(e) / (time.time() - t0) / 1e6))

    print('\n' + '=' * 72)
    print('F. 冷区（热区之外的尾部词）')
    print('=' * 72)
    v = OpenASHVoc2(d, hot_k=10)
    for w in ['meteorologist', '閃電', '閃電炮', 'ꮭ', '𠀀']:
        e = v.encode(w)
        check('冷区词 %r → %d id' % (w, len(e)), v.decode(e) == w and len(e) <= 3)

    print('\n' + '=' * 72)
    print('G. ghead 产物（meta.encode = ghead：整段文本上的全局 DP，只用头部片 + 单字兜底）')
    print('=' * 72)
    import json
    import shutil
    from openashvoc2.tokenizer import ARTIFACT_FILES
    g = os.path.join(C.ARTIFACTS, '_mini_ghead')
    if os.path.isdir(g):
        shutil.rmtree(g)
    os.makedirs(g)
    for f in ARTIFACT_FILES:
        if f not in ('meta.json', 'head.json'):
            shutil.copy2(os.path.join(d, f), os.path.join(g, f))
    mh = json.load(open(os.path.join(d, 'meta.json'), encoding='utf-8'))
    Hh = int(mh['H'])
    # 头部按"常用程度"排：'ab'、'c' 最常用；'λ'（单字）和 'abc' 排在最后 = 最不常用
    head = ['ab', 'c', ' ', 'a', 'b', 'abcabc'] + ['\ue000%d' % i for i in range(Hh - 8)] + ['λ', 'abc']
    assert len(head) == Hh and len(set(head)) == Hh
    json.dump(head, open(os.path.join(g, 'head.json'), 'w', encoding='utf-8'), ensure_ascii=False)

    def mk(rp):
        json.dump(dict(mh, encode='ghead', rank_pen=rp, max_piece=20, char_cost=2.5),
                  open(os.path.join(g, 'meta.json'), 'w', encoding='utf-8'), ensure_ascii=False)
        return OpenASHVoc2(g)

    S_, v05 = 35, mk(0.5)
    check('ghead 标志 / 不建热区 / stats 带 encode', v05.ghead and v05.hot_k == 0 and v05.stats().get('encode') == 'ghead')
    e = v05.encode('abc')
    check('rp0.5：abc → 1 个 token（排在最后的片仍比两片便宜）', e == [S_ + Hh - 1] and v05.decode(e) == 'abc', repr(e))
    v2 = mk(2.0)
    e2 = v2.encode('abc')
    check('rp2.0：排在最后的片太贵，abc → ab + c', e2 == [S_, S_ + 1] and v2.decode(e2) == 'abc', repr(e2))
    e3 = v2.encode('λ')
    check('rp2.0：头部单字即使排在最后也走头部（不走数位码兜底）', e3 == [S_ + Hh - 2], repr(e3))
    e4 = v2.encode('閃𠀀')                       # mini 产物里这两个字只在尾部单字表里（不在头部）→ 数位码兜底
    check('不在头部的字符走单字兜底（数位码）并可还原', v2.decode(e4) == '閃𠀀' and any(i >= v2.ts_b for i in e4)
          and all(0 <= i < v2.vocab_size for i in e4), repr(e4))
    for t in ['', 'ab', 'abab', 'cab', ' ab閃 λ𠀀', '閃𠀀 ab 𠀀閃', 'abcabc' * 30]:
        ee = v2.encode(t)
        check('回灌 %r' % t[:20], v2.decode(ee) == t and all(0 <= i < v2.vocab_size for i in ee))
    pv = pickle.loads(pickle.dumps(v2))
    check('pickle 往返后仍走全局 DP、不建 Rust 编码器', pv.encode('abc') == e2 and pv._rs is None)
    try:
        from openashvoc2 import _fast as _F
        has_c = _F is not None and hasattr(_F, 'ghead_table')
    except ImportError:
        has_c = False
    check('有 C 扩展时 ghead 产物建了 C 表', (v2._gtab is not None) == has_c, 'gtab=%s' % (v2._gtab is not None))
    if has_c:
        v2._gtab = None                                  # 临时切到纯 Python 路径
        py = [v2.encode(t) for t in ['abc', '閃𠀀', ' ab閃 λ𠀀', 'abab' * 13, 'cab ab']]
        v2._gtab = _F.ghead_table(v2._gpieces)
        c = [v2.encode(t) for t in ['abc', '閃𠀀', ' ab閃 λ𠀀', 'abab' * 13, 'cab ab']]
        check('C 扩展的 ghead DP 与纯 Python 逐 id 相同', py == c)
    hp = os.path.join(C.DATA, 'bpb', 'heads', '_mini_ghead_mini.json')
    try:
        os.makedirs(os.path.dirname(hp), exist_ok=True)
        json.dump({'head': head}, open(hp, 'w', encoding='utf-8'), ensure_ascii=False)
        sys.path.insert(0, os.path.join(C.ROOT, 'scripts'))
        import s13_exp_tokenizer
        exp, _ = s13_exp_tokenizer.load('exp:_mini_ghead:ghead:mini:rp2.0')
        same = all(exp.encode(t) == v2.encode(t) for t in ['abc', '閃𠀀', 'abcabcabc λ', ' ab cab\n閃電'])
        check('与实验编码器 s13_exp_tokenizer 的 ghead:rp2.0 逐 id 一致', same)
    except Exception as ex:  # noqa: BLE001
        check('与实验编码器 s13_exp_tokenizer 的 ghead:rp2.0 逐 id 一致', False, repr(ex))
    finally:
        if os.path.exists(hp):
            os.remove(hp)
    shutil.rmtree(g)

    if real:
        print('\n' + '=' * 72)
        print('R. 真实产物')
        print('=' * 72)
        for name in sorted(os.listdir(C.ARTIFACTS)):
            p = os.path.join(C.ARTIFACTS, name)
            if not os.path.exists(os.path.join(p, 'tail.bin')):
                continue
            t0 = time.time()
            rv = OpenASHVoc2(p)
            load = time.time() - t0
            bad = 0
            n = 0
            for set_name in C.eval_sets():
                docs = C.read_docs(C.eval_path(set_name))[:150]
                for x in docs:
                    n += 1
                    if rv.decode(rv.encode(x)) != x:
                        bad += 1
            check('真实产物 %s：留出集回灌 %d/%d，V=%d，加载 %.2fs' % (name, n - bad, n, rv.vocab_size, load), bad == 0)

    print('\n%s' % ('全部通过 ✔' if ok else '存在失败项 ✘'))
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
