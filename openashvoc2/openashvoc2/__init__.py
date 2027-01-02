# -*- coding: utf-8 -*-
"""OpenASHVoc2 — OpenASH 代理词表分词器的升级版（rjieba 加速 + 前导空格贴词 + 词表重收集 + 子词兜底 + 数位寻址优化）。

独立研究目录，不修改仓库里已有的 open_ash_voc.py / new_openash_voc.py。
    from openashvoc2 import load
    voc = load('u16_ml')                    # artifacts/u16_ml：65,536 个 id，全语言权重，12 个留出集全部超过 BPE o200k
    voc = load('u16_ml_dp')                 # artifacts/u16_ml_dp：同样 65,536 个 id 的 ghead 版——头部 = 同语料 BPE 的高频片 + 西里尔片，
                                             # 编码是整段文本上的全局 DP（不分词、不查尾部词典）；给 LM 训练用：1 亿 token 的 BPB 对照里
                                             # 13 个评测集全部低于 BPE / o200k / cl100k（docs/04 §10A）。压缩率低于 u16_ml；编码有 C 扩展时约 10 M 字符/s
    voc = load('u16')                       # artifacts/u16：65,536 个 id，中文为主权重（中文混合比初代高 62%）
    ids = voc.encode('您好，Transformer 模型！')
    assert voc.decode(ids) == '您好，Transformer 模型！'
接口与初代 OpenASHVoc 兼容：encode / decode / token_to_id / id_to_token / ts0；
模型词表大小照旧写 len(voc.token_to_id) + 1（== vocab_size + 1）。
token id 与初代不兼容，模型需要从头训练。

编码器（tokenizer 模块）是懒导入的：只用 corpus / 路径常量的脚本（取数据、统计）不会加载 numpy / rjieba / 扩展模块，
也不会占住 _rs.pyd / _fast.pyd（Windows 上被加载的扩展文件不能覆盖，scripts/build_rs.py 重新编译时需要它没有被占用）。
"""
import os

__all__ = ['OpenASHVoc2', 'IncrementalDecoder', 'Segmenter', 'load', 'ARTIFACTS']
__version__ = '2.0.0'
ARTIFACTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'artifacts')


def load(name='u16', hot_k=None, hmm=None):
    """加载 artifacts/<name>/ 下的词表产物。
    hot_k：热区条数（None = 默认 80 万，见 tokenizer.DEFAULT_HOT_K；hot_k=400000 省内存，1200000 更快）；
    hmm：rjieba 的 HMM 开关。
    有 Rust 单趟编码器（scripts/build_rs.py）时编码整段交给它；否则有 C 扩展（scripts/build_fast.py）就用 C；都没有就用纯 Python。
    三条路径的编码结果相同。"""
    from .tokenizer import OpenASHVoc2
    return OpenASHVoc2(os.path.join(ARTIFACTS, name), hot_k=hot_k, hmm=hmm)


def __getattr__(name):
    if name in ('OpenASHVoc2', 'IncrementalDecoder'):
        from . import tokenizer as _T
        return getattr(_T, name)
    if name == 'Segmenter':
        from .segment import Segmenter
        return Segmenter
    raise AttributeError('module %r has no attribute %r' % (__name__, name))
