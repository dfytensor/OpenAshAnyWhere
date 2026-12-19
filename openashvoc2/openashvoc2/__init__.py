# -*- coding: utf-8 -*-
"""OpenASHVoc2 — OpenASH 代理词表分词器的升级版（rjieba 加速 + 前导空格贴词 + 词表重收集 + 子词兜底 + 数位寻址优化）。

独立研究目录，不修改仓库里已有的 open_ash_voc.py / new_openash_voc.py。
    from openashvoc2 import load
    voc = load('u16_ml')                    # artifacts/u16_ml：65,536 个 id，全语言权重，12 个留出集全部超过 BPE o200k
    voc = load('u16')                       # artifacts/u16：65,536 个 id，中文为主权重（中文混合比初代高 62%）
    ids = voc.encode('您好，Transformer 模型！')
    assert voc.decode(ids) == '您好，Transformer 模型！'
接口与初代 OpenASHVoc 兼容：encode / decode / token_to_id / id_to_token / ts0；
模型词表大小照旧写 len(voc.token_to_id) + 1（== vocab_size + 1）。
token id 与初代不兼容，模型需要从头训练。
"""
import os

from .segment import Segmenter  # noqa: F401
from .tokenizer import OpenASHVoc2, IncrementalDecoder  # noqa: F401

__all__ = ['OpenASHVoc2', 'IncrementalDecoder', 'Segmenter', 'load', 'ARTIFACTS']
__version__ = '2.0.0'
ARTIFACTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'artifacts')


def load(name='u16', hot_k=None, hmm=None):
    """加载 artifacts/<name>/ 下的词表产物。
    hot_k：热区条数（None = 默认 80 万，见 tokenizer.DEFAULT_HOT_K；hot_k=400000 省内存，1200000 更快）；
    hmm：rjieba 的 HMM 开关。
    有 C 扩展（scripts/build_fast.py 编译）时自动启用，没有就用纯 Python，编码结果相同。"""
    return OpenASHVoc2(os.path.join(ARTIFACTS, name), hot_k=hot_k, hmm=hmm)
