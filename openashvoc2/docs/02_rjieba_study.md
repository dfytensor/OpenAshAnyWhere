# 02 · rjieba 调研与 jieba 差异实测

## 1. rjieba 是什么

| 项 | 事实 |
|---|---|
| 包 | `rjieba`（PyPI），当前 0.2.2（2026-10-26），MIT |
| 本体 | [messense/rjieba-py](https://github.com/messense/rjieba-py)：[jieba-rs](https://github.com/messense/jieba-rs) 0.12.1（Rust）的 PyO3 绑定，abi3 wheel（Windows 用 `cp39-abi3-win_amd64`，3.5 MB） |
| 初始化 | `rjieba.Jieba()` 0.06 s（内置词典直接编译进二进制；Python jieba 首次要建缓存 0.5–1 s） |
| API | `Jieba()` / `Jieba.empty()` / `.cut(text, hmm=True) -> list[str]` / `.cut_all(text)` / `.cut_for_search(text, hmm=True)` / `.tag(text, hmm=True)` / `.tokenize(text, mode='default'|'search', hmm=True)`（返回 `(词, 起, 止)`）/ `.add_word(word, freq=None, tag=None)` / `.has_word(word)` / `.suggest_freq(segment)` / `.clear()`；模块级函数封装一个全局实例 |
| 实例 | 各实例词典互相独立；`add_word` 立即生效、**不降速**（+20,000 词后 9.9 M 字/s，与 9.0 M 字/s 持平） |
| 注意 | `suggest_freq` 对未登录多字串返回 1（Python jieba 会给一个可用频次），回灌词要自己给频次；孤立代理字符会抛 `UnicodeEncodeError` |
| 线程 | Rust 段用 `py.detach` 释放 GIL，但瓶颈在把结果转成 Python `str`，线程最多 1.6× → 并行要用多进程 |

## 2. 与 Python jieba 的切分差异（留出集实测，`scripts/s02_study_diff.py`）

对照三种切分：jieba `HMM=True`、rjieba `hmm=True`、两边都关 HMM。

| 留出集 | 字符数 | 字/token jieba→rjieba | HMM 开：文档完全一致 | **两边关 HMM：文档完全一致** | 旧词典命中率 jieba→rjieba |
|---|---|---|---|---|---|
| zh_ufw（网页） | 2,014,468 | 1.691 → 1.701 | 63.8% | **100.0%** | 98.82% → 98.59% |
| zh_mm（minimind 指令） | 331,451 | 1.697 → 1.700 | 93.8% | **100.0%** | 99.16% → 99.08% |
| mm_tail（数学/代码/多语） | 606,237 | 1.896 → 1.909 | 72.5% | **100.0%** | 99.45% → 99.15% |
| zh_sft | 737,714 | 1.900 → 1.924 | 58.5% | **100.0%** | 99.51% → 99.01% |
| zh_wiki | 1,091,331 | 1.748 → 1.759 | 76.3% | **100.0%** | 88.48% → 88.17% |
| en_ufw（英文网页） | 5,613,583 | 2.836 → 2.869 | 17.3% | **100.0%** | 99.65% → 99.15% |
| en_mm（英文问答） | 1,579,840 | 2.142 → 2.171 | 31.3% | **100.0%** | 99.77% → 99.21% |
| en_gut（Gutenberg） | 1,122,248 | 2.504 → 2.514 | 19.6% | **100.0%** | 94.86% → 94.65% |
| code_stack（87 种语言） | 12,854,082 | 1.973 → 2.146 | 7.9% | **100.0%** | 96.38% → 94.20% |
| code_repo（本仓库+标准库） | 1,734,468 | 1.748 → 1.901 | 0.9% | **100.0%** | 98.31% → 95.48% |
| xlang（de/es/fr/it/pt/ru） | 1,695,988 | 2.338 → 2.346 | 63.1% | **100.0%** | 84.16% → 83.99% |

结论：

1. **中文完全一致**。HMM 开着时，rjieba 相对 jieba"多产出"的 token **100% 是带连接符的 ASCII 串**
   （11 个留出集合计 22.6 万个，非 ASCII 的只有 4 个）：jieba 在 `-` `_` `.` 处切开，rjieba 保持整体。

   | jieba（HMM=True） | rjieba（hmm=True） |
   |---|---|
   | `'e' '.' 'g'` | `'e.g'` |
   | `'long' '-' 'term'` | `'long-term'` |
   | `'hidden' '_' 'size'` | `'hidden_size'` |
   | `'java' '.' 'lang' '.' 'String'` | `'java.lang.String'` |
   | `'self' '-' 'attention'` | `'self-attention'` |
   | `'2024' '-' '01' '-' '01T12'` | `'2024-01-01T12'` |

   未知纯字母数字词（`Transformer`、`AzureOpenAI`、`iPhone15ProMax`）两边都整体保留——这点和"jieba 会把英文拆成字母"的传言不同，
   jieba 的 `finalseg` 用 `[a-zA-Z0-9]+(?:\.\d+)?%?` 把英文词整块吐出。
2. **两边都关 HMM 时逐文档 100% 一致**（2,832 万字符）。所以 `hmm=False` 可以当作"与 jieba(HMM=False) 逐 token 对齐"的模式；
   默认用 `hmm=True`，因为它只在 ASCII 上多合并、不会更差。
3. 对旧词典 `vocabulary_nnn.json`（452 万条）的命中率只下降 0.1–2.8 个百分点，但**未覆盖的正是新单元**：
   带连接符的 ASCII 串（`e.g`、`long-term`、`background-color`、`utf-8`、`nn.Linear`）、繁体中文词（`連結`、`美國`、`文獻`——
   zh_wiki 命中率只有 88%）、新的人名/专名（`蒙图`、`邝露`、`申伟光`）、代码标识符（`isinstance`、`ValueError`）、`\r\n`。
   这就是"切分变了，词表必须按 rjieba 重新收集"的依据。
4. 空白：rjieba 把每个空格单独切成 `' '`、`\r\n` 是一个 token、连续换行逐个输出——英文/代码里空格是 token 大户，
   必须靠短语回并吸收（见 03 设计）。

## 3. 速度（单核，同机同语料）

| 语料 | Python jieba | rjieba | 倍数 |
|---|---|---|---|
| minimind 4,000 篇（109 万字，hmm=True） | 0.47 M 字/s | 8.9 M 字/s | 19× |
| 同上（关 HMM） | 0.56 M 字/s | 10.1 M 字/s | 18× |
| zh_ufw 留出集 | 0.32 M 字/s | 7.1 M 字/s | 22× |
| zh_wiki | 0.34 | 8.3 | 25× |
| en_ufw | 0.69 | 30.1 | 44× |
| en_gut | 0.73 | 26.7 | 37× |
| code_stack | 0.83 | 28.7 | 35× |
| code_repo | 0.85 | 16.6 | 20× |

rjieba 的耗时主要是为每个 token 创建 Python `str` 对象（约 180 ns/个），切分本身更快；整篇传入比切成 512 字小块慢 25%，
所以按文档整体切分即可。`add_word` 2 万个词后速度不变。

## 4. 对升级版的直接决定

- 用 `hmm=True`；带连接符的 ASCII 串整体进词典，查不到时再按连接符拆（退化为 jieba 的结果，不会更差）。
- 词表统计必须用 rjieba 的真实输出（本目录 s03/s04），不能沿用 `vocabulary_nnn.json` 的频次。
- 并行用多进程；每个 worker 自己加载产物，产物必须加载快、内存小。
