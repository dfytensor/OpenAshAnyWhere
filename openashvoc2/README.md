# OpenASHVoc2 — OpenASH 代理词表分词器的升级版

> 目标：在**不动初代 `open_ash_voc.py` 及其词表**的前提下，做一个独立的升级版：切分引擎换成 **rjieba**（jieba 的 Rust 实现，快 20 倍以上），
> 按 rjieba 的真实切分**重新收集词表**，并优化分词策略、子词兜底与数位分配，使**每个 token 的字节利用率在中文、英文、代码上超过 BPE**
> （o200k / cl100k）。映射逻辑仍然是初代那一套（少量数位 token 组合寻址百万级词典）。本目录自带虚拟环境，仓库其余部分零改动。
>
> 定位：**中文、英文、代码优先**。在本项目的 12 个留出集上全部超过 o200k；按公开基准 Tokka-Bench 的口径，中文和英文两项排第一，
> 其它 97 种语言落后（见"结果速览"）。

| 文档 | 内容 |
|---|---|
| [`docs/01_openashvoc_inventory.md`](docs/01_openashvoc_inventory.md) | 现有 OpenASHVoc 的全部事实：映射逻辑、产物实测、调用方接口、上一版尝试、相关研究 |
| [`docs/02_rjieba_study.md`](docs/02_rjieba_study.md) | rjieba 调研：API、与 Python jieba 的逐 token 差异实测、速度 |
| [`docs/03_design.md`](docs/03_design.md) | 设计：切分策略（前导空格贴词、r1/r2/r4 规则）、词表重收集、数位分配优化、子词兜底层、速度工程（含 C 扩展） |
| [`docs/04_results.md`](docs/04_results.md) | 测定结果：压缩率、与 BPE 的等预算对照、新旧设计对照、消融、速度、公开基准、结论与不足 |
| [`results/summary.md`](results/summary.md) | 由 `summarize.py` 自动生成的全部表格 |
| [`results/public_bench.md`](results/public_bench.md) | 公开基准逐语言结果（Tokka-Bench 口径，99 种语言对 7 个已公布的分词器） |
| [`results/minimind_fallback.md`](results/minimind_fallback.md) | MiniMind 官方分词器（ByteLevel BPE，6,400）实测：单独压缩率、当兜底的效果 |

## 目录结构

```
openashvoc2/
├── .venv/                 独立环境（Python 3.13.3：rjieba 0.2.2 / jieba 0.42.1 / numpy / pyarrow / tiktoken / tokenizers）
├── openashvoc2/           包
│   ├── segment.py         切分层：rjieba + 非 CJK 字母串成词 + 前导空格贴词 + 短语回并（trie + 贪心最长匹配）
│   ├── tokenizer.py       OpenASHVoc2 编解码器（1 码 / 2 码 / 3 码 寻址，永不 unk）
│   ├── vocab_build.py     词表重新收集 + (H, a, b) 分配优化 + 产物落盘
│   ├── stats.py           多进程统计 worker（raw 词频 / n-gram / 回并后的单元频次）
│   ├── subword.py         子词兜底层（ascii / latin / cyr 三张表，标识符切分，带空格的首子词）
│   ├── corpus.py          语料抽样、路径、混合权重预设（default / bilingual / multilingual）
│   └── _fast.c            可选的 C 扩展源码（成词、回并、映射、解码的 C 实现）；编译产物不进库
├── scripts/
│   ├── build_fast.py      编译 _fast 扩展（Windows 用 MSVC Build Tools，其它平台用 cc）；没有它也能跑
│   ├── s00_fetch_ext.py       抓取补充数据集（UFW-en / 中文维基 / 多语言代码）
│   ├── s00b_fetch_ru.py       抓取俄文维基分片（统计语料 ru 来源）
│   ├── s00c_fetch_de.py       抓取德文维基分片（统计语料 de 来源）
│   ├── s01_sample_corpus.py   构建统计语料与留出评测集
│   ├── s01b_add_xlang.py      统计语料补 xlang 来源（德/西/法/意/葡）
│   ├── s01c_eval_ru.py        俄文留出集 eval_ru
│   ├── s02_study_diff.py      rjieba vs jieba 差异研究
│   ├── s03_collect_stats.py   raw token 频次 + 2/3/4-gram（--rule r1|r2|r4，默认前导空格贴词）
│   ├── s03b_learn_subwords.py 学习子词表（ascii / latin / cyr + 带前导空格的首子词）
│   ├── s04_build_vocab.py     短语回并 ↔ 词表分配 迭代到自洽，产出各 profile（--weights / --force-subwords / --dump-units）
│   ├── s04b_variants.py       消融（不做回并 / 关闭子词 / 子词不强制 / 只优化中文）
│   ├── s04c_weight_sweep.py   权重扫描（复用单元频次，只重做词表分配；按"相对 o200k 的最小余量"选权重）
│   ├── s05_evaluate.py        留出集压缩率 / 无损 / 速度（对比初代、上一版、BPE）
│   ├── s06_bench.py           加载 / 内存 / 编解码吞吐 / 热区大小 / 多进程扩展性
│   ├── s07_bpe_baseline.py    同语料、同预算的 ByteLevel BPE 基线（6,400 / 32k / 65k / 131k）
│   ├── s08_minimind_fallback.py  MiniMind 官方分词器剖析 + 当兜底的效果
│   ├── s09_public_bench.py    公开基准（Tokka-Bench 口径）：取样 / 评测 / 报表
│   ├── s09b_public_report.py  公开基准报表（results/public_bench.md）
│   ├── remote.py              只用 HTTP Range 请求远程读 parquet（s09 取样用）
│   ├── summarize.py           汇总成 Markdown 表（results/summary.md）
│   ├── compare_example.py      同一段文本在 初代 / OpenASHVoc2 / BPE 下的切分对比
│   └── tokenize_corpus2.py     生产落盘（与仓库 tokenize_corpus.py 同格式）
├── tests/
│   ├── test_tokenizer.py      布局 / 无损 / 不动点 / 流式解码 / pickle / 冷区（--real 跑真实产物）
│   ├── test_attach.py         前导空格贴词、拉丁扩展子词表、统计与编码同一套切法
│   ├── test_fast.py           C 扩展与纯 Python 逐 id 等价（没有扩展时跳过）
│   └── fuzz_roundtrip.py      随机/对抗输入的无损回灌模糊测试
├── artifacts/<profile>/       词表产物（见"怎么选 profile"；不进 git）
├── data/                      统计语料分片、留出集、补充数据集（不进 git）
├── results/                   JSON 结果 + summary.md + public_bench.md
└── docs/                      上面四篇文档
```

## 快速开始

```powershell
cd F:\OpenASH2605\openashvoc2
.\.venv\Scripts\python.exe scripts\build_fast.py          # 可选：编译 C 扩展（编码快 1.6–1.8 倍，解码快 4–5 倍）
.\.venv\Scripts\python.exe -X utf8 tests\test_tokenizer.py --real
.\.venv\Scripts\python.exe -X utf8 tests\test_attach.py
.\.venv\Scripts\python.exe -X utf8 tests\test_fast.py     # 没有 C 扩展时自动跳过
.\.venv\Scripts\python.exe -X utf8 tests\fuzz_roundtrip.py u16_ml 20000
```

```python
import sys
sys.path.insert(0, r'F:\OpenASH2605\openashvoc2')
from openashvoc2 import load
voc = load('u16_ml')      # 65,536 个 id，全语言权重：12 个留出集全部超过 o200k；中文为主的配比用 load('u16')
ids = voc.encode('您好，Transformer 模型！node.js 与 2024-01-01')
assert voc.decode(ids) == '您好，Transformer 模型！node.js 与 2024-01-01'
print(voc.vocab_size, voc.token_to_id['<|im_start|>'], voc.ts0)    # 65536 1 ... special id 与初代相同（<|pad|> 是 0）
```

## 从零复现整条流水线

```powershell
# 1. 数据：补充数据集 + 统计语料 + 留出集（13 个来源、7.45 亿字符；12 个留出集）
.\.venv\Scripts\python.exe scripts\s00_fetch_ext.py
.\.venv\Scripts\python.exe scripts\s00b_fetch_ru.py
.\.venv\Scripts\python.exe scripts\s00c_fetch_de.py
.\.venv\Scripts\python.exe scripts\s01_sample_corpus.py
.\.venv\Scripts\python.exe scripts\s01b_add_xlang.py
.\.venv\Scripts\python.exe scripts\s01c_eval_ru.py
# 2. 统计：raw 词频 + n-gram（约 2 分钟），子词表（约 2 分钟）
.\.venv\Scripts\python.exe scripts\s03_collect_stats.py --workers 24 --rule r4
.\.venv\Scripts\python.exe scripts\s03b_learn_subwords.py --size 12000 --latin-size 8000 --cyr-size 6000 --sp-size 1000
# 3. 全语言权重（目标：所有留出集超过 o200k）：65k 先收敛，131k 从它的回并集合出发
.\.venv\Scripts\python.exe scripts\s04_build_vocab.py --workers 24 --rule r4 --weights multilingual --suffix _ml --profiles 65536 --force-subwords all --dump-units
.\.venv\Scripts\python.exe scripts\s04_build_vocab.py --workers 24 --rule r4 --weights multilingual --suffix _ml --profiles 131072 --force-subwords all --init-merges artifacts\u16_ml\merges.json
#    （可选）权重扫描：s04c_weight_sweep.py --units units_u16_ml.pkl --vmax 65536 --grid grid.json
# 4. 中文为主权重的一族（6 个规模，约 40 分钟）
.\.venv\Scripts\python.exe scripts\s04_build_vocab.py --workers 24 --rule r4 --weights default --profiles 65536,23005,32768,6400,98304,131072 --force-subwords auto --init-merges artifacts\u16_ml\merges.json
# 5. 评测、基线、基准、公开基准、汇总
.\.venv\Scripts\python.exe scripts\s05_evaluate.py --tokenizers legacy,new135k,cl100k,o200k,voc2:u16_ml,voc2:v131072_ml,voc2:u16,voc2:v131072
.\.venv\Scripts\python.exe scripts\s07_bpe_baseline.py
.\.venv\Scripts\python.exe scripts\s06_bench.py --artifact u16_ml
.\.venv\Scripts\python.exe scripts\s09_public_bench.py fetch     # Tokka-Bench 口径的 100 种语言样本（经 hf-mirror，约 200 MB）
.\.venv\Scripts\python.exe scripts\s09_public_bench.py eval
.\.venv\Scripts\python.exe scripts\s09_public_bench.py report
.\.venv\Scripts\python.exe scripts\summarize.py --out results\summary.md
```

规则消融（`--rule r1|r2`）需要先各收集一份 n-gram：`s03_collect_stats.py --skip-raw --rule r1` 再 `s04_build_vocab.py --rule r1 --profiles 65536 --suffix _r1`；
tid 表按规则另存（`tid_list_r1.json`），不会影响 r4 的构建。

磁盘占用：`artifacts/` 每个产物约 180 MB；`data/` 约 3.7 GB；`results/ngrams_r4.npz` 约 2.4 GB。

## 用新分词器给语料落盘（训练侧不用改）

```powershell
.\.venv\Scripts\python.exe scripts\tokenize_corpus2.py --artifact artifacts\u16_ml ^
    --src F:\OpenASH_data\ultrafineweb_zh --prefix ultrafineweb-zh-part- --first 1 --last 12 ^
    --out F:\OpenASH_data\ufw_zh_tokens_v2 --workers 16
```

产物与 `tokenize_corpus.py` 相同（`part-XXX.u16.npy` + `part-XXX.off.npy` + `manifest.json`），
manifest 记录词表 `meta.json` 的 SHA-256。默认 row-group 并行（每个 worker 独立读一个 row group）。
**注意**：新词表的 id 与初代完全不兼容，必须从头训练，不能加载初代权重或与初代 token 文件混用
（`critical_tokenization` 的结论：中途换词表比一开始定好更差）。

## 接入现有训练/评测脚本

初代脚本里是 `from open_ash_voc import OpenASHVoc` + `voc = OpenASHVoc(agent_voc_path=...)`。换成：

```python
from openashvoc2 import load
voc = load('u16_ml')                    # 或 'u16'（中文为主）、'v6400' / 'legacy23k' / 'v32768'（小模型）
```

之后 `voc.encode(...)`、`voc.decode(...)`、`voc.token_to_id.get("<|im_start|>")`、`voc.ts0`、`len(voc.token_to_id) + 1`
这些用法都和初代一致（special token 的 id 一个没变）。WSL 侧同样可用：`pip install rjieba`（manylinux abi3 wheel）；
C 扩展在 Linux / macOS 上用同一个 `scripts/build_fast.py` 编译（需要 gcc 或 clang），不编译也能跑，结果相同。
唯一的行为差别：新词表永不 unk，正文里出现 `<|pad|>` 这样的串不会被当成 special（和初代一样按普通文本编码）。

## 怎么选 profile

| 产物 | 真实 id 数 | 权重 | 适用 |
|---|---|---|---|
| `v6400` | 6,400 | 中文为主 | MiniMind 同规模；中文混合比同预算 BPE 高 17%，英文高 54% |
| `legacy23k` | 23,005 | 中文为主 | 与初代同规模，直接替换初代词表（模型结构不变）：中文混合 4.42（初代 3.05） |
| `v32768` | 32,768 | 中文为主 | 小模型（≤ 100M 参数）想要更高压缩率 |
| `u16` | 65,536 | 中文为主 | uint16 数据管线的上限；纯中文配比压缩率最高（中文混合 4.93，比 o200k 高 41%） |
| `v98304` / `v131072` | 98,304 / 131,072 | 中文为主 | 大模型；需要 uint32 落盘 |
| **`u16_ml`** | 65,536 | 全语言 | **中英代码混排：12 个留出集全部超过 o200k（200,019）**，中文混合仍高 32% |
| `v131072_ml` | 131,072 | 全语言 | 同上，余量更大（最小 +8.9%，中文混合 +45%） |

## 结果速览

留出集 bytes/token（UTF-8 字节 ÷ token id 数；完整表见 [`docs/04_results.md`](docs/04_results.md) 与 [`results/summary.md`](results/summary.md)）：

| 分词器 | 真实 id 数 | 中文网页 zh_ufw | **中文混合** | 英文网页 en_ufw | 代码 code_stack | 其它语言 xlang | 俄文 ru | 赢 o200k 的留出集 |
|---|---|---|---|---|---|---|---|---|
| 初代 OpenASHVoc（jieba） | 23,004 | 3.24 | 3.05 | 2.63 | 1.40 | 1.54 | 1.02 | — |
| BPE cl100k（GPT-4） | 100,277 | 2.33 | 2.40 | 4.81 | 3.09 | 3.53 | 3.53 | 1 / 12 |
| BPE o200k（GPT-4o） | 200,019 | 3.38 | 3.50 | 4.87 | 3.08 | 3.82 | 5.58 | — |
| OpenASHVoc2 u16（中文为主权重） | 65,536 | **4.74** | **4.93（+41%）** | 4.71 | 3.00 | 2.89 | 2.21 | 7 / 12 |
| **OpenASHVoc2 u16_ml（全语言权重）** | 65,536 | 4.41 | **4.61（+32%）** | **5.31（+9%）** | **3.18（+3%）** | **3.93（+3%）** | **6.04（+8%）** | **12 / 12** |
| **OpenASHVoc2 v131072_ml（全语言权重）** | 131,072 | **4.85（+44%）** | **5.08（+45%）** | **5.86（+21%）** | **3.39（+10%）** | **4.15（+9%）** | **6.42（+15%）** | **12 / 12** |

括号内是相对 o200k 的提升。"中文混合" = zh_ufw + zh_mm + zh_sft + zh_wiki + mm_tail 按字节加权。

和**同语料、同权重、同预算**的 BPE 比（更公平的基线）：中文为主配比下，6,400 → 65,536 时中文混合高 6%–17%、英文高 21%–54%、
代码高 19%–32%；131,072 时中文混合打平（−0.1%），英文、代码仍高约 20%。全语言配比下：`u16_ml` 比同预算 BPE 中文混合高 3%、
英文高 22%、代码高 18%、全部高 13%；`v131072_ml` 高 5% / 28% / 20% / 16%。

**公开基准**（[Tokka-Bench](https://github.com/bgub/tokka-bench) 口径，99 种语言各 2 MiB，对 7 个已公布的分词器；
详见 [`results/public_bench.md`](results/public_bench.md)）：`v131072_ml` 在中文（4.520，比 Kimi K2 的 4.156 高 8.8%）和
英文（5.306，比 gpt-oss 的 4.585 高 15.7%）两项排第一；其它 97 种语言落后，几何平均相对 gpt-oss 低 39%（俄文 −6%、法德文 −9% 到 −12%、
日文 −37%、阿拉伯文 −63%）。所以对外只能说是"中文、英文优先"的分词器，不是多语言通用的。

**速度**（同机单进程，空闲机器，留出集全文，含 C 扩展）：`u16_ml` 首次编码中文 1.8 M 字符/s、英文 4.4 M 字符/s、代码 3.7 M 字符/s
（缓存热了以后 2.2 / 6.7 / 5.1；初代 0.39–0.81，快 4.5–9.7 倍），解码 10–17 M id/s，16 进程并行 17–18 M 字符/s；加载 2.1 s
（初代 9.7 s），常驻内存 +549 MB（初代 +1,295 MB）；词表大小不影响编码路径。没有 C 扩展时编码约为上面的 55%–60%，解码约为 1/4。
详见 docs/04 第 8 节。
