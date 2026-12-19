# 01 · 现有 OpenASHVoc 信息收集整理

> 目的：在动手升级之前，把仓库里与 OpenASHVoc（分词器/词表）有关的全部事实摸清楚。本文所有数字都是在
> `F:\OpenASH2605` 上实测/读码得到的（2026-12-19），没有引用未经验证的说法。

## 1. 相关文件一览

| 文件 | 大小 | 角色 |
|---|---|---|
| `open_ash_voc.py` | 215 行 | **初代分词器** `OpenASHVoc`：jieba + 代理词表（2 码 / 3 码寻址），全仓库 60+ 训练/评测脚本在用 |
| `open_ash_voc_agent.json` | 311 MB | 初代词表产物（被 `.gitignore` 忽略）：`token_to_id` / `id_to_token` / `agent_token_to_token_id` / `agent_token_id_to_token` |
| `vocabulary_nnn.json` | 82 MB | 基础词表 `{"voc": [4,519,134 个串], "count": 4519134}`，初代与升级尝试共同的数据源 |
| `config.py` | 4 行 | `agent_voc_path="open_ash_voc_agent.json"`, `voc_path='open_ash_voc.json'`, `agent_voc_size=6400`, `agent_two=100` |
| `new_openash_voc.py` | 305 行 | **上一版升级尝试** `NewOpenASHVoc`：领域漏斗挖短语 + 数位寻址 + 字节兜底（词表 135,086） |
| `new_openash_voc.json`、`new_openash_voc_k{20000,50000,100000}.json` | 各 56.6 MB | 上一版尝试的产物（HEAD_K 扫描），依赖 `F:\夸克\领域分词最终方案\domain_miner.py` |
| `test_voc_pipeline.py` / `test_voc_final.py` / `test_voc_sweep.py` | — | 上一版尝试的五级链条测试 / 验收测试 / HEAD_K 扫描 |
| `tokenize_corpus.py` | 150 行 | 生产用分词落盘脚本（Windows 侧 `.venv`，多进程，uint16 输出），产物在 `F:\OpenASH_data\ufw_zh_tokens` |
| `F:\夸克\领域分词最终方案\` | — | 领域分词研究：`domain_miner.py`（频次 + PMI + 邻熵 + 虚词过滤）、`corpus.py`、`evaluate.py`、`param_search.py`、6 个实验脚本、3 个 userdict |
| `critical_tokenization/` | — | 临界分词实证研究（α≈1、中文以字为内禀单元、V_opt ∝ N^{2/3}、动态词表不如固定词表） |
| `open_ash_dataset.py` / `open_ash_infer.py` / `trainer_utils.py` | — | 分词器的调用方：决定升级版必须保持的接口 |

## 2. 初代 OpenASHVoc（`open_ash_voc.py`）

### 2.1 映射逻辑（"少量 token id 表达巨型词表"的核心）

```
[0, 35)            35 个 special token（<|pad|>=0 … <|unk|>=10 … </tool_response>=34）
[35, 20909)        1 码区：约 2,590 个单字符 + 18,284 个高频词（jieba 切出来的 token 直接命中 → 1 个 id）
[20909, 21721)     ts_0 … ts_811     2 码高位数位
[21721, 22533)     te_0 … te_811     2 码低位数位      (ts_i, te_j) → 第 i·812 + j 条，共 812² = 659,344 条
[22533, 22690)     rs_0 … rs_156     3 码高位数位
[22690, 22847)     rc_0 … rc_156     3 码中位
[22847, 23004)     re_0 … re_156     3 码低位          (rs_i, rc_j, re_k) → 第 i·157² + j·157 + k 条，共 157³ = 3,869,893 条
```

- 真实 token id 数 **23,004**（模型 `vocab_size = len(token_to_id) + 1 = 23,005`，README 记作 "23,004 + 1 padding"）。
- 数位 token 共 2,095 个（2×812 + 3×157），可寻址 **4,529,237** 条词典：659,344 条走 2 码、3,869,892 条走 3 码。
- 编码：`jieba.lcut(text)` → 词在 `token_to_id` → 1 码；词在代理词表 → 2 或 3 码；否则逐字符（字符同样先查 1 码区再查代理词表），都不中则 `<|unk|>`（id 10，**有损**）。
- 解码：按 token 名字前缀（`ts`/`te`/`rs`/`rc`/`re` + `str.replace`）做状态机，再查 `agent_token_id_to_token`。
- 生成代理词表（`flag=True`）：`thr = int(total ** 0.33)`，`two = int(sqrt(total − thr³))`，迭代缩减直到 1 码区至少留 `voc_size` 条；把 BMP 中"非控制字符"（Unicode 类别不以 C 开头，或为 Co/Cn）全部补进词典，末尾再丢 1 个（U+FFFF）。
- 已知细节：数位 token 占用字符串名（`"ts1"` 这类真实串会与数位冲突）；jieba 实例懒加载且可 pickle；`decode` 只认名字前缀，流式生成时靠 `ts0`（= 20,909）判断"数位还没凑齐"。

### 2.2 产物实测（`open_ash_voc_agent.json`）

| 项 | 数值 |
|---|---|
| JSON 加载时间 | 9.2 s（311 MB，四个字典，其中两个各 452.9 万项） |
| `token_to_id` / `id_to_token` | 23,003 / 23,004 项，id 0–23003 连续 |
| 代理词表构成 | ASCII 词 3,198,907；含汉字词 1,285,109；其它 45,221 |
| 代理词表长度分布 | 1 字符 63,827；2 字符 632,071；3 字符 603,671；4–11 字符 30 万–40 万/档；≥12 字符 691,983 |

### 2.3 基础词表 `vocabulary_nnn.json`

- 4,519,134 条、无重复；ASCII 3,212,215、含汉字 1,291,804、其它 15,115。
- 前 35,440 条是按频次排好的**单字符**（`' ', 'e', 't', 'a', 'o', 'i', 'n', 's', …`），其后是按频次排序的词：
  第 1,000 位附近 `100 / environmental / why / 除 / seen`，第 20,000 位附近 `船舶 / Toyota / 生产商`，
  第 100,000 位附近 `钻机 / 开发部 / 汪峰`，第 100 万位附近 `新民市 / Onigiri / 斯波蒂菲`。
- 来源应是某个大规模英文词频表 + 中文词 + 全 BMP 字符（英文词条占 71%）。**英文词条只有在 jieba 把整个词切成一个 token 时才会被用到**。

### 2.4 调用方与必须保持的接口

| 调用点 | 用到的接口 |
|---|---|
| `open_ash_dataset.py`（Pretrain/SFT/DPO/RL 数据集） | `tokenizer.encode(text)`；`tokenizer.token_to_id.get("<|im_start|>")` 等 special id 直接拼进序列 |
| `open_ash_infer.py` | `encode` / `decode`；流式生成用 `tokenizer.ts0` 判断数位 token 并暂存未凑齐的码 |
| 各训练脚本（`train_pretrain.py`、`train_full_sft.py`、frsm*/wdlm/hrc/kint/copyfirst 等 60+ 处） | `OpenASHVoc(agent_voc_path=…)`；模型 `vocab_size = len(voc.token_to_id) + 1` |
| `tokenize_corpus.py` | 多进程 `Pool` + `voc.encode`，token 以 **uint16** 落盘（要求词表 < 65,536） |

`tokenize_corpus.py` 的生产实测（`F:\OpenASH_data\ufw_zh_tokens\manifest.json`）：Ultra-FineWeb zh 每个分片
约 7.515 亿字符 → 5.712 亿 token，**0.760 token/字符 = 1.316 字/token**；12 个 worker 耗时 289–344 s
（合计约 2.2–2.6 M 字符/s，单进程约 0.19 M 字符/s）。

## 3. 上一版升级尝试 NewOpenASHVoc（`new_openash_voc.py`）

- 流水线：① `DomainMiner`（jieba 打底 + 频次 + PMI≥4 + 邻熵≥0.3 + 虚词过滤）在 minimind 上挖短语 → ② `jieba.add_word` 回灌 →
  ③ 域频统计 → ④ 组装 `[special][chars 30,315][head K 词][hi×D][lo×D][256 字节 token]`，D=2240，短语 14,272 条 → ⑤ 评测。
- 真实词表 135,086（HEAD_K=100,000 时）：**比初代大 5.9 倍**，只能用 uint32 落盘；只有 2 码层（D² = 5.02 M ≥ 尾部 4.67 M），没有 3 码层。
- 无损靠 256 个字节 token；数位不再占用字符串名。
- 仍然基于 Python jieba（慢），且词表文件 56.6 MB JSON。
- 扫描结论（`test_voc_sweep.py`）没有落盘成结果文件；三份 `k20000/k50000/k100000` 产物字节数完全相同（56,586,342），只有 head/tail 分界不同。

## 4. 领域分词研究（`F:\夸克\领域分词最终方案`）里可复用的结论

- `DomainMiner` 四层漏斗：频次主导排序、PMI 与邻熵只做过滤；默认 `min_pmi=4.0, min_entropy=0.3` 由 4 档噪声 × 6 组参数的 maximin 搜出。
- `test_merge_idea.py` 验证了"符号第二次出现就合并"本质是在线贪心字典压缩（LZW），会产生大量伪词。
- `test_head_curve.py` 模拟过"有限头部 + 数位寻址尾部"的压缩曲线（K=18k/50k/150k/500k/词级上限），但结果未存档。
- 这些脚本都没有处理 **ASCII/英文** 的系统性差异，也没有把"短语回并"做成编码期可复现的规则。

## 5. 仓库内相关研究（`critical_tokenization/`）对本次设计的约束

- 中文以**字**为内禀临界单元，英文以子词为单位；α≈1（Zipf）是稳健的好分词区。
- 词表规模与模型规模：最优词表 V_opt ∝ N^{2/3}，embedding 占比 2Vd/N 约 12–15% 为宜；100M 模型硬上 32k 词表会有一半参数在 embedding。
- 中途切换词表比一开始就定好更差 → **新词表必须是一个独立的、从头训练用的新分词器**，不能和初代混用。

## 6. 对升级版的直接含义

1. 接口保持：`encode` / `decode` / `token_to_id` / `ts0` / `len(token_to_id)+1`，special token 的 id 不变。
2. 映射逻辑保持：special + 1 码区 + 2 码 (ts,te) + 3 码 (rs,rc,re)。
3. 需要改的：
   - 引擎换成 rjieba（快 20 倍以上），并按 rjieba 的切分重新收集词表（尤其是带连接符的 ASCII 串）；
   - 头部名额按"节省的 token 数"分配而不是按词频；
   - 永不 unk（全部码点可寻址）；
   - 产物加载要快、内存要小（初代 9.2 s / 数 GB）；
   - 默认 profile 的真实 id 数 ≤ 65,536，以继续使用 uint16 的数据管线。
