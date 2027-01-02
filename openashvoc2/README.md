# OpenASHVoc2 — OpenASH 代理词表分词器的升级版

> 目标：在**不动初代 `open_ash_voc.py` 及其词表**的前提下，做一个独立的升级版：切分引擎换成 **rjieba**（jieba 的 Rust 实现，快 20 倍以上），
> 按 rjieba 的真实切分**重新收集词表**，并优化分词策略、子词兜底与数位分配，使**每个 token 的字节利用率在中文、英文、代码上超过 BPE**
> （o200k / cl100k）。映射逻辑仍然是初代那一套（少量数位 token 组合寻址百万级词典）。本目录自带虚拟环境，仓库其余部分零改动。
>
> 定位：两套产物。**`_ml`（中英代码优先）**：在本项目的 12 个留出集上全部超过 o200k；按公开基准 Tokka-Bench 的口径，中文和英文两项排第一，
> 其它语言落后。**`_xl`（多语言版）**：99 种语言上 53 种排第一、几何平均比 gpt-oss（200k）高 12%（131k 个 id），中文、英文仍是第一；
> 262k 的 `v262144_xl` 是 76 种排第一、高 18%，中英代码不比 `_ml` 差。
> 速度：Rust 单趟编码器，中文热了以后是 tiktoken 的 1.6 倍，一个进程 16 线程 32 M 字符/s。
> 另做了一组小规模的 BPB 训练对照（见"结果速览"）：CPU 上（4.8M 参数、10M token）同预算下优于 BPE，但压缩率的优势没有等比例地变成 BPB 的优势。
> 2026-01-02 在 GPU 上按同样口径放大到 2,570 万参数、1 亿 token 复核：**原 `u16_ml` 路线被同语料 BPE 65k 反超 15%**（尾部数位码学不出规律）；
> 为此做了升级版 **`u16_ml_dp`**（换头 + 整段文本上的全局 DP）：**bpb_set −1.2%、加权总分 −3.5%，两项都低于所有参照；13 个评测集上都低于最强的同语料 BPE 65k 和 o200k / cl100k**（seed 1）。逐集和"所有参照里最好的那个"比是 8/13 更低，代码和小词表 BPE 各占几项，见 docs/04 §10A。
> 它是给 LM 训练用的；只看压缩率仍是 `u16_ml` / `_xl` 高。详见 docs/04 §10A。

| 文档 | 内容 |
|---|---|
| [`docs/01_openashvoc_inventory.md`](docs/01_openashvoc_inventory.md) | 现有 OpenASHVoc 的全部事实：映射逻辑、产物实测、调用方接口、上一版尝试、相关研究 |
| [`docs/02_rjieba_study.md`](docs/02_rjieba_study.md) | rjieba 调研：API、与 Python jieba 的逐 token 差异实测、速度 |
| [`docs/03_design.md`](docs/03_design.md) | 设计：切分策略（前导空格贴词、r1/r2/r4 规则）、词表重收集、数位分配优化、子词兜底层、速度工程（C 扩展、Rust 单趟编码器）、多语言版（宽模式成词、按文字分子词表） |
| [`docs/04_results.md`](docs/04_results.md) | 测定结果：压缩率、与 BPE 的等预算对照、新旧设计对照、消融、速度、公开基准、BPB 训练对照、结论与不足 |
| [`results/summary.md`](results/summary.md) | 由 `summarize.py` 自动生成的全部表格 |
| [`results/public_bench.md`](results/public_bench.md) | 公开基准逐语言结果（Tokka-Bench 口径，99 种语言对 7 个已公布的分词器） |
| [`results/bpb_report.md`](results/bpb_report.md) | BPB 训练对照：同 token 数 / 同字节数 / 同算力三种口径的表和训练曲线 |
| [`results/bpb_gpu_report.md`](results/bpb_gpu_report.md) | BPB 训练对照的 GPU 规模一轮（2,570 万参数、1 亿 token）：含升级版 `u16_ml_dp`（ghead）对全部参照的逐集结果 |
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
│   ├── corpus.py          语料抽样、路径、混合权重预设（default / bilingual / multilingual / xl）
│   └── _fast.c            可选的 C 扩展源码（成词、回并、映射、解码的 C 实现）；编译产物不进库
├── rs/                    可选的 Rust 单趟编码器（cargo crate，pyo3 abi3）：分词 → 成词 → 贴空格 → 回并 → 映射一趟做完，热循环不持有 GIL
├── .venv_bpb/             BPB 训练对照专用的环境（CPU 版 torch），与上面的 .venv 分开
├── scripts/
│   ├── build_fast.py      编译 _fast 扩展（Windows 用 MSVC Build Tools，其它平台用 cc）；没有它也能跑
│   ├── build_rs.py        编译 Rust 单趟编码器（需要 Rust 工具链；Windows 上自动配 MSVC 环境）；没有它也能跑
│   ├── make_release.py    打 Release 资产：各产物的 zip、预编译扩展、源码包、SHA256SUMS
│   ├── s00_fetch_ext.py       抓取补充数据集（UFW-en / 中文维基 / 多语言代码）
│   ├── s00b_fetch_ru.py       抓取俄文维基分片（统计语料 ru 来源）
│   ├── s00c_fetch_de.py       抓取德文维基分片（统计语料 de 来源）
│   ├── s00d_fetch_fw2.py      抓取 FineWeb-2 的 97 种语言（多语言版的统计语料；跳过公开基准用过的开头部分）
│   ├── s01_sample_corpus.py   构建统计语料与留出评测集
│   ├── s01b_add_xlang.py      统计语料补 xlang 来源（德/西/法/意/葡）
│   ├── s01c_eval_ru.py        俄文留出集 eval_ru
│   ├── s01d_ml_sources.py     把 97 种语言按文字归并成 26 个统计来源 + 各自的留出集（多语言版）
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
│   ├── s10a_bpb_data.py       BPB 训练对照的数据：与统计语料、留出集都不重叠的 LM 训练池 + 各分词器的 token 流
│   ├── s10b_bpb_train.py      BPB 训练对照的训练器（在 .venv_bpb 里跑：固定模型 / 数据 / 步数，只换分词器）
│   ├── s10c_bpb_report.py     BPB 训练对照的报表（results/bpb_report.md）
│   ├── s11_template_probe.py  "带槽位的框架收成模板"能省多少 id 的探测（留出集上最多省 2.5%，是上界；不做；docs/04 §12）
│   ├── s12_tokka_bench.py     用 Tokka-Bench 仓库自己的 run_benchmark() 跑 OpenASHVoc2（放进它的 contrib/openashvoc2/ 里用）
│   ├── remote.py              只用 HTTP Range 请求远程读 parquet（s09 / s00d 取样用）
│   ├── summarize.py           汇总成 Markdown 表（results/summary.md）
│   ├── compare_example.py      同一段文本在 初代 / OpenASHVoc2 / BPE 下的切分对比
│   └── tokenize_corpus2.py     生产落盘（与仓库 tokenize_corpus.py 同格式）
├── tests/
│   ├── test_tokenizer.py      布局 / 无损 / 不动点 / 流式解码 / pickle / 冷区（--real 跑真实产物）
│   ├── test_attach.py         前导空格贴词、拉丁扩展子词表、统计与编码同一套切法
│   ├── test_fast.py           C 扩展与纯 Python 逐 id 等价（没有扩展时跳过）
│   ├── test_rs.py             Rust 单趟编码器与 C / 纯 Python 路径逐 id 等价 + 并发 / pickle / 代理字符回退（没有扩展时跳过）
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
.\.venv\Scripts\python.exe scripts\build_rs.py            # 可选：编译 Rust 单趟编码器（需要 Rust 工具链）；有它时优先用它
.\.venv\Scripts\python.exe -X utf8 tests\test_tokenizer.py --real
.\.venv\Scripts\python.exe -X utf8 tests\test_attach.py
.\.venv\Scripts\python.exe -X utf8 tests\test_fast.py     # 没有 C 扩展时自动跳过
.\.venv\Scripts\python.exe -X utf8 tests\test_rs.py       # 没有 Rust 扩展时自动跳过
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
# 6. 多语言版（_xl）：FineWeb-2 的 97 种语言 → 按文字归并 → 另一套统计（--tag _xl --wide-letters）→ 131k / 262k 词表
.\.venv\Scripts\python.exe scripts\s00d_fetch_fw2.py --mb 6 --workers 2        # 经 hf-mirror，约 740 MB；被限流会自动退避重试
.\.venv\Scripts\python.exe scripts\s01d_ml_sources.py
.\.venv\Scripts\python.exe scripts\s03_collect_stats.py --workers 24 --rule r4 --tag _xl --wide-letters
.\.venv\Scripts\python.exe scripts\s03b_learn_subwords.py --tag _xl --wide-letters --latin-size 10000 --cyr-size 5000 --ml-size 1200 --ml-sp 150 --ascii-exclude lat
.\.venv\Scripts\python.exe scripts\s04_build_vocab.py --workers 24 --rule r4 --weights xl --suffix _xl --tag _xl --wide-letters --profiles 131072,262144 --force-subwords all
.\.venv\Scripts\python.exe scripts\s05_evaluate.py --tokenizers legacy,new135k,cl100k,o200k,voc2:u16_ml,voc2:v131072_ml,voc2:u16,voc2:v131072,voc2:v131072_xl,voc2:v262144_xl
.\.venv\Scripts\python.exe scripts\s09_public_bench.py eval --artifacts u16_ml,v131072_ml,v131072_xl,v262144_xl
.\.venv\Scripts\python.exe scripts\s09_public_bench.py report
# 7. BPB 训练对照（CPU 版 torch 装在 .venv_bpb：python -m venv .venv_bpb 后 pip install torch numpy psutil）
.\.venv\Scripts\python.exe scripts\s10a_bpb_data.py                                   # 训练池 + 各分词器的 token 流（约 15 分钟）
.\.venv_bpb\Scripts\python.exe scripts\s10b_bpb_train.py --tok voc2_u16_ml --seed 1 --steps 611 --threads 14    # 每个分词器、每个 seed 一次；6,400–65,536 id 的约 1–5 小时
.\.venv\Scripts\python.exe scripts\s10c_bpb_report.py                                  # → results/bpb_report.md
# 7b. GPU 规模的 BPB 对照与升级版 u16_ml_dp（ghead）——模型 2,570 万参数、1 亿 token；详见 docs/04 §10A
.\.venv\Scripts\python.exe scripts\s15a_ru_cyr_pieces.py 16000                                                  # ru 统计语料上的 BPE 16k（西里尔片）
.\.venv\Scripts\python.exe scripts\s15_make_bpb_head.py --profile u16_ml --recipe poolcyr --cyr 12000 --cyr-source bpe16k   # 头部
.\.venv\Scripts\python.exe scripts\s16_make_ghead_artifact.py --base u16_ml --recipe poolcyr12k --name u16_ml_dp --rank-pen 2.0   # 产物 + 自检
.\.venv\Scripts\python.exe scripts\s10a_bpb_data.py --tokenizers exp:u16_ml:ghead:poolcyr12k:rp2.0 --skip-pool              # 对照实验用的 token 流
.\.venv_bpb\Scripts\python.exe scripts\s10b_bpb_train.py --tok exp_u16_ml_ghead_poolcyr12k_rp2.0 --seed 1 --steps 3052 --batch 64 --ctx 512 --d 512 --layers 8 --heads 8 --device cuda --fp16 --loss-chunk 128 --accum 2 --keep-final   # 每个分词器、每个 seed 一次，RTX 2070 上约 57 分钟
.\.venv\Scripts\python.exe scripts\s10c_bpb_report.py --runs results\bpb_gpu\runs --tag gpu                      # → results/bpb_gpu_report.md
# 8. 打 Release 资产（词表 zip、预编译扩展、源码包、SHA256SUMS）到 dist/
.\.venv\Scripts\python.exe scripts\make_release.py
```

规则消融（`--rule r1|r2`）需要先各收集一份 n-gram：`s03_collect_stats.py --skip-raw --rule r1` 再 `s04_build_vocab.py --rule r1 --profiles 65536 --suffix _r1`；
tid 表按规则另存（`tid_list_r1.json`），不会影响 r4 的构建。

磁盘占用：`artifacts/` 每个产物约 180 MB；`data/` 约 3.7 GB；`results/ngrams_r4.npz` 约 2.4 GB。

## 用新分词器给语料落盘（训练侧不用改）

```powershell
# 多进程（每个 worker 各加载一份词表）
.\.venv\Scripts\python.exe scripts\tokenize_corpus2.py --artifact artifacts\u16_ml ^
    --src F:\OpenASH_data\ultrafineweb_zh --prefix ultrafineweb-zh-part- --first 1 --last 12 ^
    --out F:\OpenASH_data\ufw_zh_tokens_v2 --workers 16
# 或多线程（需要 Rust 单趟编码器：一个进程、一份词表，N 个线程并行编码）
.\.venv\Scripts\python.exe scripts\tokenize_corpus2.py --artifact artifacts\u16_ml ^
    --src F:\OpenASH_data\ultrafineweb_zh --prefix ultrafineweb-zh-part- --first 1 --last 12 ^
    --out F:\OpenASH_data\ufw_zh_tokens_v2 --threads 16
```

产物与 `tokenize_corpus.py` 相同（`part-XXX.u16.npy` + `part-XXX.off.npy` + `manifest.json`），
manifest 记录词表 `meta.json` 的 SHA-256。`--workers` 是 row-group 并行（每个 worker 独立读一个 row group）；`--threads` 是同一个进程里
多线程编码（Rust 编码器的热循环不持有 GIL），文档顺序与 parquet 相同，两种模式产物一致。
**注意**：新词表的 id 与初代完全不兼容，必须从头训练，不能加载初代权重或与初代 token 文件混用
（`critical_tokenization` 的结论：中途换词表比一开始定好更差）。

## 接入现有训练/评测脚本

初代脚本里是 `from open_ash_voc import OpenASHVoc` + `voc = OpenASHVoc(agent_voc_path=...)`。换成：

```python
from openashvoc2 import load
voc = load('u16_ml')                    # 或 'u16'（中文为主）、'v6400' / 'legacy23k' / 'v32768'（小模型）
voc = load('u16_ml_dp')                 # 同样 65,536 个 id 的 ghead 版：给 LM 训练用（docs/04 §10A）；编码是整段文本上的全局 DP，有 C 扩展时约 10 M 字符/s（没有扩展时纯 Python 约 0.9 M）
```

之后 `voc.encode(...)`、`voc.decode(...)`、`voc.token_to_id.get("<|im_start|>")`、`voc.ts0`、`len(voc.token_to_id) + 1`
这些用法都和初代一致（special token 的 id 一个没变）。同一个 `voc` 可以被多个线程同时使用（Rust 编码器的热循环不持有 GIL）。
WSL 侧同样可用：`pip install rjieba`（manylinux abi3 wheel）；Rust 编码器在 Linux / macOS 上用同一个 `scripts/build_rs.py` 编译
（需要 Rust 工具链 + cc），C 扩展用 `scripts/build_fast.py`；都不编译也能跑，结果相同，只是慢一些。
唯一的行为差别：新词表永不 unk，正文里出现 `<|pad|>` 这样的串不会被当成 special（和初代一样按普通文本编码）。

## 怎么选 profile

| 产物 | 真实 id 数 | 权重 | 适用 |
|---|---|---|---|
| `v6400` | 6,400 | 中文为主 | MiniMind 同规模；中文混合比同预算 BPE 高 17%，英文高 54% |
| `legacy23k` | 23,005 | 中文为主 | 与初代同规模，直接替换初代词表（模型结构不变）：中文混合 4.42（初代 3.05） |
| `v32768` | 32,768 | 中文为主 | 小模型（≤ 100M 参数）想要更高压缩率 |
| `u16` | 65,536 | 中文为主 | uint16 数据管线的上限；纯中文配比压缩率最高（中文混合 4.93，比 o200k 高 41%） |
| `v98304` / `v131072` | 98,304 / 131,072 | 中文为主 | 大模型；需要 uint32 落盘 |
| **`u16_ml`** | 65,536 | 全语言 | **中英代码混排：12 个留出集全部超过 o200k（200,019）**，中文混合仍高 32%。注意：给 1 亿 token 规模的 LM 训练用时，BPB 比同语料 BPE 65k 差 15%（docs/04 §10A），那种用途请用 `u16_ml_dp` |
| **`u16_ml_dp`** | 65,536 | 全语言（ghead） | **给 LM 训练用**：头部 = 同语料 BPE 的高频片 + 12k 西里尔片，整段文本上的全局 DP（`rank_pen` 2.0）；BPB 对照（2,570 万参数、1 亿 token）里 bpb_set −1.2%、加权总分 −3.5%，两项都低于所有参照；13 个评测集全部低于同语料 BPE 65k。压缩率低于 `u16_ml`（英文、代码尤其）；编码有 C 扩展时约 10 M 字符/s（纯 Python 约 0.9 M）。docs/04 §10A |
| `v131072_ml` | 131,072 | 全语言 | 同上，余量更大（最小 +8.9%，中文混合 +45%） |
| `v131072_xl` | 131,072 | 多语言（99 种） | 公开基准上 **53 种语言排第一**、几何平均相对 gpt-oss +12%；中文、英文仍是第一。代价：中文 / 英文 / 代码比 `_ml` 低 5%–9% |
| **`v262144_xl`** | 262,144 | 多语言（99 种） | **公开基准 76 种语言排第一、赢 gpt-oss 85 种、几何平均相对 gpt-oss +18%**；中文 4.831、英文 5.495 都是第一；自建 12 个留出集全部高于 o200k，中英代码不比 `_ml` 差。需要 uint32 落盘；id 数比 gpt-oss 多 31% |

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
| OpenASHVoc2 v131072_xl（多语言版） | 131,072 | 4.61（+36%） | 4.84（+38%） | 5.45（+12%） | 3.07（−0.5%） | 3.96（+4%） | 6.22（+12%） | 11 / 12 |
| OpenASHVoc2 v262144_xl（多语言版） | 262,144 | **5.11（+51%）** | **5.37（+53%）** | **6.08（+25%）** | **3.22（+4%）** | **4.28（+12%）** | **6.67（+20%）** | **12 / 12** |

括号内是相对 o200k 的提升。"中文混合" = zh_ufw + zh_mm + zh_sft + zh_wiki + mm_tail 按字节加权。

和**同语料、同权重、同预算**的 BPE 比（更公平的基线）：中文为主配比下，6,400 → 65,536 时中文混合高 6%–17%、英文高 21%–54%、
代码高 19%–32%；131,072 时中文混合打平（−0.1%），英文、代码仍高约 20%。全语言配比下：`u16_ml` 比同预算 BPE 中文混合高 3%、
英文高 22%、代码高 18%、全部高 13%；`v131072_ml` 高 5% / 28% / 20% / 16%。

**公开基准**（[Tokka-Bench](https://github.com/bgub/tokka-bench) 口径，99 种语言各 2 MiB，对 7 个已公布的分词器；
详见 [`results/public_bench.md`](results/public_bench.md)）：

| 99 种语言，每种 2 MiB | u16_ml（65,536） | v131072_ml（131,072） | **v131072_xl（131,072，多语言版）** | **v262144_xl（262,144）** |
|---|---|---|---|---|
| 8 个分词器里排第一 | 1 种 | 2 种 | **53 种** | **76 种** |
| 赢 gpt-oss（200k） | 3 种 | 4 种 | **62 种** | **85 种** |
| 中文 | 4.111 | **4.520**（第一，比 Kimi K2 高 8.8%） | 4.357（第一，高 4.8%） | 4.831（第一，高 16.2%） |
| 英文 | 4.829 | **5.306**（第一，比 gpt-oss 高 15.7%） | 4.953（第一，高 8.0%） | 5.495（第一，高 19.8%） |
| 几何平均：相对 gpt-oss / 相对"7 个里每种语言最好的" | −41.5% / −45.5% | −39.0% / −43.1% | **+12.0% / +4.3%** | **+18.4% / +10.3%** |

`_ml` 是中英代码优先的词表，其它语言落后（俄文 −6%、法德文 −9% 到 −12%、日文 −37%、阿拉伯文 −63%）。`_xl` 把 97 种语言的 FineWeb-2 网页文本
（各 4–11 MB，与基准样本零重叠）放进统计语料、给每种文字学子词表之后，日文 −13%、韩文 −2%、阿拉伯文 −4%、希腊文 +22%、泰文 −6%；
拉丁字母的大语种（德、法、西、葡、荷）仍比 gpt-oss / Gemma 3 低 7%–16%。它的统计语料和基准同分布，所以这是"同一套设计铺到 99 种语言、
131k 个 id 够用"的证据，不是数据完全对等的比较。`v131072_xl` 的代价是中英代码比 `_ml` 低 5%–9%；要两边都要就用 262k 的 `v262144_xl`
（自建 12 个留出集全部高于 o200k，中英代码不比 `_ml` 差）。

这 4 个产物的结果文件已用 Tokka-Bench 仓库自己的 `run_benchmark()` 复跑并提交给它（[bgub/tokka-bench#7](https://github.com/bgub/tokka-bench/pull/7)，
脚本 `scripts/s12_tokka_bench.py`）：100 种语言的 bytes/token 与 `results/public_bench.json` 逐个相同；样本与它原生加载器的输出在 99 种语言上逐字符相同
（安加语它加载不了，已公布的那一行是占位文本）。按各语言 bytes/token 的简单平均（不计代码语言），`v262144_xl` 5.081、`v131072_xl` 4.801，
高于已公布的 7 个（最高是 Gemma 3 的 4.298）。

**LM 训练对照**（BPB；CPU 小规模：[`results/bpb_report.md`](results/bpb_report.md) 与 docs/04 第 10 节；GPU 规模：[`results/bpb_gpu_report.md`](results/bpb_gpu_report.md) 与 docs/04 第 10A 节）。
固定模型结构、数据、步数，只换分词器。CPU 小规模（主干 4.8M 参数、10M token、12 个分词器、1–2 个 seed）下 **u16_ml（65k）好于 o200k（200k）**：
bpb_set −2.9%、中文 −4.0%、英文 −2.3%、代码 −7.0%、全部 −5.0%；也好于同语料、同预算的 BPE（按全部评测集：65k −6.2%，131k −3.9%，6,400 的 v6400 −1.1%；
按 bpb_set 分别是 −2.4%、−2.0%、−2.7%，对 MiniMind 的分词器 −4.4%）。**但这个结论只在那个规模上成立。** 放大到 GPU 规模（主干 25.7M 参数、1 亿 token、RTX 2070 fp16、
同训练池、同评测集）之后，**原 `u16_ml` 被同语料 BPE 65k 反超 15%**（bpb_set 2.076 对 1.804；中文 +28%、英文 +21%、代码 +20%）：41% 的字节走的"尾部词典 2–3 码"只反映词条序号，
1 亿 token 里学不出规律，而 BPE 的高频子词学得很好。按这个诊断做的升级版 **`u16_ml_dp`**（头部换成同语料 BPE 的高频片 + 12k 西里尔片，整段文本上的全局 DP，
`rank_pen` 2.0，产物格式与 decode 不变）**在 bpb_set 和加权总分上都低于所有参照，13 个评测集上都低于同语料 BPE 65k 与 o200k / cl100k**。对同语料 BPE 65k——bpb_set **−1.2%**、中文 −2.1%、英文 −2.8%、代码 −5.3%、其它 −11.4%、全部 **−3.5%**；
对 o200k——bpb_set −2.1%、全部 −6.4%；对 BPE 6,400 / MiniMind——全部 −3.3% / −3.7%。逐篇配对检验 bpb_set −1.16% ± 0.17%（128 篇，103 篇更好；这一项测的是不带西里尔片的 rp2.0 版本）。种子 2 在跑。
**但不是每个评测集都赢过每一个参照**：逐集和"所有参照里最好的那个"比，13 个里 8 个更低（bpb_set、五个中文集合、俄文、en_ufw）；code_repo / code_stack / en_mm 比最好的同语料 BPE 6,400 高 2.6% / 0.8% / 1.7%，en_gut / xlang 比初代高 4% / 12%——初代的词典偏文学语料，小词表 BPE 在代码上占优。
`u16_ml_dp` 的代价是压缩率低于 `u16_ml`（英文网页 4.15 对 5.31 字节/token）；它的全局 DP 在 C 扩展里（约 10 M 字符/s），2.0.0 版 Release 里预编译的 `_fast.pyd` 还没有这个函数，要重新编译 `scripts/build_fast.py`；`rank_pen` 只在 1 亿 token 这一个规模上定过。

**速度**（同机单进程，空闲机器，留出集全文，带 Rust 单趟编码器）：`u16_ml` 首次编码中文 3.2 M 字符/s、英文 7.8 M 字符/s、代码 5.9 M 字符/s
（缓存热了以后 5.2 / 16.7 / 11.2；初代 0.36–0.75，快 8–12 倍，热了以后 11–26 倍），解码 16 M id/s；一个进程 16 线程 32 M 字符/s
（只占一份词表的内存），16 进程 26 M 字符/s；加载 3.7 s（初代 10.6 s），常驻内存 +639 MB（初代 +1,295 MB）；词表大小不影响编码路径。
和 tiktoken 比：中文首次持平、热了以后是它的 1.6 倍，英文和代码首次约为一半、热了以后持平。没有任何扩展时编码约为上面的 1/3。
详见 docs/04 第 8 节。
