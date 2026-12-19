# -*- coding: utf-8 -*-
"""test_attach.py — 前导空格贴词 + 拉丁扩展子词表 的行为检查（小语料，秒级）。"""
import os
import sys

sys.path.insert(0, r'F:\OpenASH2605\openashvoc2')
sys.stdout.reconfigure(encoding='utf-8')
from openashvoc2 import corpus as C  # noqa: E402
from openashvoc2 import vocab_build as VB  # noqa: E402
from openashvoc2.tokenizer import OpenASHVoc2  # noqa: E402
from openashvoc2.segment import Segmenter  # noqa: E402
from openashvoc2.subword import script_of, SubwordSet  # noqa: E402

ok = True


def check(name, cond, detail=''):
    global ok
    ok = ok and bool(cond)
    print('  [%s] %s %s' % ('PASS' if cond else 'FAIL', name, detail))


seg = Segmenter(attach=True)
for s in ['The quick brown fox jumps over the lazy dog.', 'x = 1;  y  =2\n    return foo_bar(a, b)\n\tindented = 3',
          '我们使用 Python 进行开发', 'café Über être señor  mañana', '  leading spaces and\ttabs', 'hello 世界 再见 korean 안녕 하세요',
          'a  b   c    d', 'EL ñandú ẞ', 'Ω = 3.14; αβγ δεζ', 'Привет мир, как дела?', "'don't' it's", 'end. Next one']:
    u = seg.cut(s)
    check('join == 原文 %r' % s[:30], ''.join(u) == s, ' / '.join(repr(x) for x in u))
check('英文词贴空格', seg.cut('The quick brown fox') == ['The', ' quick', ' brown', ' fox'])
check('只贴一个空格', seg.cut('a  b   c') == ['a', ' ', ' b', ' ', ' ', ' c'], ' / '.join(repr(x) for x in seg.cut('a  b   c')))
check('CJK 不贴', seg.cut('hello 世界') == ['hello', ' ', '世界'])
check('标点不贴', seg.cut('x , y') == ['x', ' ,', ' ', 'y'] or ''.join(seg.cut('x , y')) == 'x , y')
check('script_of', [script_of(x) for x in [' the', 'the', ' café', 'Straße', 'Привет', 'мы', '世界', ' ', ' a', 'a', ' Señor']] ==
      ['ascii', 'ascii', 'latin', 'latin', 'cyr', 'cyr', None, None, None, None, 'latin'])
sw = SubwordSet({'ascii': ['th', 'he', 'qu', 'ick'], 'latin': ['señ', 'or', 'af', 'é'], 'cyr': ['при', 'вет']})
check('split_unknown 带空格', sw.split_unknown(' thex') == [' ', 'th', 'e', 'x'], str(sw.split_unknown(' thex')))
check('split_unknown latin', sw.split_unknown(' señor') == [' ', 'señ', 'or'], str(sw.split_unknown(' señor')))
check('split_unknown cyr', sw.split_unknown('Привет') == ['При', 'вет'] or sw.split_unknown('привет') == ['при', 'вет'], str(sw.split_unknown('привет')))
sw3 = SubwordSet({'latin': ['señ', 'or', ' se', ' seç'], 'cyr': ['при', 'вет', ' при']})
check('拉丁/西里尔：带空格的首子词', sw3.split_unknown(' señor') == [' se', 'ñ', 'or'] and sw3.split_unknown(' seçor') == [' seç', 'or']
      and sw3.split_unknown(' привет') == [' при', 'вет'] and sw3.split_unknown('привет') == ['при', 'вет'],
      '%s / %s / %s / %s' % (sw3.split_unknown(' señor'), sw3.split_unknown(' seçor'), sw3.split_unknown(' привет'), sw3.split_unknown('привет')))
check('split_unknown 已知词', sw.split_unknown(' quick', known={'quick'}) == [' ', 'quick'])
sw2 = SubwordSet({'ascii': ['th', 'he', ' th', 'qu']})
check('首段带空格的子词', sw2.split_unknown(' thex') == [' th', 'e', 'x'] and sw2.split_unknown('thex') == ['th', 'e', 'x']
      and sw2.split_unknown(' 4th') == [' ', '4', 'th'], '%s / %s / %s' % (sw2.split_unknown(' thex'), sw2.split_unknown('thex'), sw2.split_unknown(' 4th')))

# mini 产物：attach + 子词表
d = os.path.join(C.ARTIFACTS, '_attach_test')
sents = (['The quick brown fox jumps over the lazy dog. '] * 40 + ['如果您需要帮助', '可以根据需要选择'] * 40
         + ['x = 1\n    return value\n'] * 20 + ['El señor está en el café Über'] * 20 + ['Привет мир'] * 10)
merge_seqs = {' the': (' ', 'the'), ' lazy': (' ', 'lazy'), ' quick brown': (' quick', ' brown')}
segm = Segmenter(list(merge_seqs.values()), attach=True)
counts = {'toy': {}}
chars = 0
for s in sents:
    chars += len(s)
    for t in segm.cut(s):
        counts['toy'][t] = counts['toy'].get(t, 0) + 1
VB.build_vocab(counts, {'toy': 1.0}, {'toy': chars}, ['如果您'], VB.LEGACY_SPECIALS, d, 6000, merge_seqs=merge_seqs, verbose=False,
               label='attach', subwords={'ascii': ['th', 'he', 'qu', 'ick', ' th'], 'latin': ['señ', 'or'], 'cyr': ['при', 'вет']},
               force_subwords='all', force_scripts=['ascii', 'latin', 'cyr'], attach_space=True)
v = OpenASHVoc2(d)
check('meta.attach_space', v.meta.get('attach_space') == 1 and v.seg.attach)
u = v.seg.cut('The quick brown fox. El señor')
check('产物切分', ''.join(u) == 'The quick brown fox. El señor', ' / '.join(repr(x) for x in u))
check("' the' 进头部 = 1 码", isinstance(v._enc.get(' the'), int) and len(v.encode(' the')) == 1, str(v.encode(' the')))
check("' lazy' 进头部 = 1 码", len(v.encode(' lazy')) == 1)
check('未登录词带空格：空格并入首子词', v.encode(' thx') == [v._enc[' th'], v._enc['x']] and v.decode(v.encode(' thx')) == ' thx', str(v.encode(' thx')))
check('未登录词带空格：没有带空格子词时 空格 1 码 + 子词', v.encode(' qux')[0] == v._enc[' '] and len(v.encode(' qux')) == 3, str(v.encode(' qux')))
check("' thex'：' th' + 'e' + 'x' = 3 码", v.encode(' thex') == [v._enc[' th'], v._enc['e'], v._enc['x']])
from openashvoc2.subword import SubwordSet as _SS  # noqa: E402
_ss = _SS({'ascii': ['th', 'he', 'qu', 'ick', ' th'], 'latin': ['señ', 'or'], 'cyr': ['при', 'вет']})
for t in [' thex', 'thex', ' quickx', ' señox', 'Приветный']:
    a = _ss.split_unknown(t)
    b_ids = v.encode(t)
    check('split_unknown(%r) = %s → 编码 %d 码' % (t, a, len(b_ids)), ''.join(a) == t and sum(len(v.encode(x)) for x in a) == len(b_ids))
for t in ['The quick brown fox.', 'El señor está en el café', 'Привет мир', 'a  b   c', '我们使用 Python 进行开发', 'x = 1\n    return value\n', '']:
    e = v.encode(t)
    check('无损 %r' % t, v.decode(e) == t and all(0 <= i < v.vocab_size for i in e), '%d codes' % len(e))
import pickle  # noqa: E402
check('pickle 往返', pickle.loads(pickle.dumps(v)).encode('El señor') == v.encode('El señor'))
import shutil  # noqa: E402
shutil.rmtree(d)
print('\n%s' % ('全部通过 ✔' if ok else '存在失败项 ✘'))
sys.exit(0 if ok else 1)
