# OpenASH 版本迭代谱系、学术依赖与逐版本引用规范
# Version Lineage, Academic Dependencies, and Per-Version Citation Guide

> **目的 / Purpose**：像学术论文的参考文献与版本索引一样，把本仓库从初代 **OpenASH v1 (85M)** 到 **DMDA 双记忆 → 精简主干 `dy` → 精确槽位转移表 `EST` → `GM` 混合/指针线 → 上游 FLA 算子 PR #1706** 的每一次架构迭代、父子继承关系、外部论文/库依赖、精确 Git Commit SHA、实测结果（**正结果、负结果、历史误判与撤回同等透明归档**）以及**他人如何精确引用到具体版本**全部写明，确保每一个版本都可独立检索、核对与复现。
>
> - 仓库地址：`https://github.com/dfytensor/OpenAshAnyWhere`
> - 机器可读引用元数据：[`CITATION.cff`](CITATION.cff)（GitHub 首页可直接点击 **Cite this repository**）
> - 完整预注册与实验日志：[`REPORT_v35.md`](REPORT_v35.md)
> - **当前阶段目标（2026-12-23 用户重定）**：只要利用 SSD 规模效应不断超过自己——每代模型在激活参数不超过原始模型的前提下，靠盘上参数（放多少、放什么、怎么用）超过上一代；不再以超过 MiniCPM5-1B-Base 为阶段目标（见 REPORT「目标重定标（2026-12-23）」）

---

## 一、如何引用本工作（How to Cite）

### 1.1 引用整个仓库（General Repository Citation）

**BibTeX：**
```bibtex
@misc{dfytensor2026openash,
  author       = {dfytensor},
  title        = {OpenASH: Softmax-Free Linear Attention, Dual-Memory Delta Architecture (DMDA), Exact Slot Transition Tables (EST), and Context-Gated Pointer Copy (EST-PTR)},
  year         = {2026},
  howpublished = {GitHub repository},
  url          = {https://github.com/dfytensor/OpenAshAnyWhere},
  note         = {Version lineage, pre-registrations, and verdicts indexed in VERSION\_LINEAGE.md and REPORT\_v35.md}
}
```

**GB/T 7714 / APA 文本格式：**
- **GB/T 7714**：dfytensor. OpenASH: Softmax-Free Linear Attention, Dual-Memory Delta Architecture (DMDA), Exact Slot Transition Tables (EST), and Context-Gated Pointer Copy (EST-PTR)[CP/OL]. GitHub, 2026. https://github.com/dfytensor/OpenAshAnyWhere.
- **APA 7**：dfytensor. (2026). *OpenASH: Softmax-free linear attention, dual-memory delta architecture (DMDA), exact slot transition tables (EST), and context-gated pointer copy (EST-PTR)* [Computer software]. GitHub. https://github.com/dfytensor/OpenAshAnyWhere

### 1.2 精确引用某个具体版本（Per-Version Granular Citation 规范）

在论文中引用本仓库的某一个特定架构变体、实验判读或算子时，**请务必同时注明**：
1. **版本代号与 `arch` 键**（如 `v53dye2`、`GM-5 (gdnm5)`、`GM-6 (gdnm6)`、`v53dmk`、`decay_max_scan`）；
2. **精确 Git Commit SHA**（下表「实现/预注册 SHA」与「判读 SHA」均已逐条核对）；
3. **对应提交的永久树链接**：`https://github.com/dfytensor/OpenAshAnyWhere/tree/<commit_sha>`；
4. **若引用的是依赖上游 FLA/GDN 的版本（如 `GM-1..GM-6` 或 `v3.6+`），请按学术惯例同时引用对应的原始论文与软件库（见第二节 `[R1]`–`[R17]`）**。

具体版本的现成 BibTeX 模板见本文[**第五节**](#五逐版本可直接复制的-bibtex-模板)。

---

## 二、外部学术文献与软件依赖（External References `[R1]`–`[R17]`）

本仓库所有版本对外部论文、算子库、数据集与评测基准的依赖统一编号如下，后文版本表中以 `[R#]` 交叉引用：

| 编号 | 文献 / 软件 | 完整引用信息 | 本项目依赖关系 |
|---|---|---|---|
| **`[R1]`** | **FLA (`flash-linear-attention`)** | Songlin Yang and Yu Zhang. *FLA: A Triton-Based Library for Hardware-Efficient Implementations of Linear Attention Mechanisms*. GitHub, 2024. `https://github.com/fla-org/flash-linear-attention` | `v3.6+` 主记忆/侧记忆调用 `chunk_gated_delta_rule` / `chunk_delta_rule`；`GM-1..GM-6` 复用 `GatedDeltaNetForCausalLM` 与 `FusedCrossEntropyLoss`；PR #1706 向该库贡献 `decay_max_scan` |
| **`[R2]`** | **Gated DeltaNet (GDN)** | Songlin Yang, Jan Kautz, and Ali Hatamizadeh. *Gated Delta Networks: Improving Mamba2 with Delta Rule*. ICLR 2025 (arXiv:2412.06464). | 本项目核心等规模对照基线（`full_gdn_bs32_160k`，106.29M）；`v53dms` 侧记忆门控衰减机制来源；`GM-1..GM-6` 的主干架构 |
| **`[R3]`** | **DeltaNet / Fast Weight Programmers** | Songlin Yang, Bailin Wang, Yu Zhang, Yikang Shen, and Yoon Kim. *Parallelizing Linear Transformers with the Delta Rule over Sequence Length*. NeurIPS 2024 (arXiv:2406.06484); Imanol Schlag, Kazuki Irie, and Jürgen Schmidhuber. *Linear Transformers Are Secretly Fast Weight Programmers*. ICML 2021. | `v3.6` 起的主记忆与侧记忆 Delta 规则写入、WY 块化框架 |
| **`[R4]`** | **Mamba-2 / SSD** | Tri Dao and Albert Gu. *Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality*. ICML 2024 (arXiv:2405.21060). | `baseline_fla.py` 对照基线 `m2`；深度可分离因果短卷积组件设计参考 |
| **`[R5]`** | **Neural Cache / Pointer Sentinel / kNN-LM** | Edouard Grave, Armand Joulin, and Nicolas Usunier. *Improving Neural Language Models with a Continuous Cache*. ICLR 2017; Stephen Merity, Caiming Xiong, James Bradbury, and Richard Socher. *Pointer Sentinel Mixture Models*. ICLR 2017; Urvashi Khandelwal et al. *Generalization through Memorization: Nearest Neighbor Language Models*. ICLR 2020. | `v53dye` / `v53dye2` / `GM-5` 精确槽位转移表（EST）与 `GM-6`（`EST-PTR`）直通词表复制指针的思想渊源 |
| **`[R6]`** | **NoPE (No Positional Encoding)** | Amirhossein Kazemnejad, Inkit Padhi, Karthikeyan Natesan Ramamurthy, Payel Das, and Siva Reddy. *The Impact of Positional Encoding on Length Generalization in Transformers*. NeurIPS 2023. | `v53dmn`（NOPE-1）去掉输入端绝对位置嵌入的动机与理论对照 |
| **`[R7]`** | **LoomFormer** | *LoomFormer: Depth-Axis Linear Attention with Dynamic Read Ports* (arXiv:2611.30634, 2026). | `v53dml` / `v53dmq` 侧记忆动态读端口与查询归一化移植实验（单旋钮阴性对照归档） |
| **`[R8]`** | **DPO & GRPO** | Rafael Rafailov et al. *Direct Preference Optimization: Your Language Model is Secretly a Reward Model*. NeurIPS 2023; Zhihong Shao et al. *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models*. arXiv:2402.03300, 2024. | OpenASH-85M、`ASH-F1`、`dms@160k`、`dmk@160k`、`dmk@120k` 的后训练 RL 验收链 |
| **`[R9]`** | **MiniMind 预训练语料** | jingyaogong. *MiniMind* pretraining dataset (`pretrain_cached_1270238_384.pt`, 491.5M tokens/epoch). GitHub, 2024. `https://github.com/jingyaogong/minimind` | `v3.5` 至 `GM-6` 全部配对预训练与官方四探针 bench 语料 |
| **`[R10]`** | **C-Eval** | Yuzhen Huang, Yuzhuo Bai, Zhihao Zhu, et al. *C-Eval: A Multi-Level Multi-Discipline Chinese Evaluation Suite for Foundation Models*. NeurIPS 2023. | 85M / `ASH-F1` / `dms` / `dmk` 后训练知识问答验收基准（48 科目 1,250 验证题） |
| **`[R11]`** | **Triton** | Philippe Tillet, H. T. Kung, and David Cox. *Triton: An Intermediate Language and Compiler for Tiled Neural Network Computations*. MAPL 2019. | 本项目 `triton_ops.py`、`fused_*_ops.py`、`gdn_mem_fast.py` 以及上游 FLA PR #1706 的 GPU 内核实现 |
| **`[R12]`** | **PyTorch** | Jason Ansel et al. *PyTorch 2: Faster Machine Learning Through Dynamic Python Bytecode Transformation and Graph Compilation*. ASPLOS 2024. | 全仓库模型、训练、自动微分、融合 AdamW 与回归框架底座 |
| **`[R13]`** | **Product-Key Memory (PKM)** | Guillaume Lample, Alexandre Sablayrolles, Marc'Aurelio Ranzato, Ludovic Denoyer, and Hervé Jégou. *Large Memory Layers with Product Keys*. NeurIPS 2019 (arXiv:1907.05242). | `spm.py`（UFW-1 乘积键记忆层）的 `n_side × n_side` 精确分解检索与查询样本数据相关子键初始化 |
| **`[R14]`** | **Memory Layers at Scale** | Vincent-Pierre Berges, Barlas Oğuz, Daniel Haziza, Wen-tau Yih, Luke Zettlemoyer, and Gargi Ghosh. *Memory Layers at Scale*. arXiv:2412.09764 (2024 / 2025). | `spm.py`（UFW-1）输入硅门控 `silu(W_g h) ⊙ Σ softmax(s) V_i`、等活跃参数替换部分 FFN 与逐行稀疏更新思路 |
| **`[R15]`** | **Ultra-FineWeb & MiniCPM5-1B** | OpenBMB. *Ultra-FineWeb* (`OpenBMB/Ultra-FineWeb`, `ultrafineweb_zh`) & *MiniCPM5-1B-Base* (ModelScope). 2025–2026. | UFW-1 起的中文大规模预训练语料（5.70B token，10 分片）与外部 BPB 标尺参照（1.08B / >1T token，留出 BPB 1.0304） |
| **`[R16]`** | **jieba / rjieba（中文分词）** | Sun Junyi. *jieba: 中文分词组件*. GitHub, 2012. `https://github.com/fxsjy/jieba`；messense. *jieba-rs*（Rust 实现，0.12.1）与 *rjieba-py*（PyO3 绑定，Python 包 `rjieba` 0.2.2）. `https://github.com/messense/jieba-rs` | 两代分词器的切分引擎：初代 `open_ash_voc.py`（Python jieba）与 OpenASHVoc2（`openashvoc2/`，rjieba）；UFW-TA 起用于训练语料分词 |
| **`[R17]`** | **nv-uefi-unlocker（UEFI 预驱动 GPU 解锁）** | physicsdolphin. *nv-uefi-unlocker v2.2.1*. GitHub, 2026. `https://github.com/physicsdolphin/nv-uefi-unlocker`（GPL-2.0-only） | 只用于「GPU 固件级解锁 A/B」这一次硬件条件变更实验：在 NVIDIA 驱动加载之前解除 GeForce 张量核心 FP32 累加路径的限速（不刷 VBIOS，断电即复原）。它不是模型的依赖；是否在解锁状态下训练由预注册判据决定，见 REPORT「GPU 固件级解锁 A/B」各节 |

---

## 三、全仓库架构演化谱系图（Lineage DAG）

```text
OpenASH v1 (85M, cummax 无 softmax, ee5dc0f)
  └─▶ v2 (7bb0254) ─▶ v3.5–v3.7 (三通道: 衰减最大值扫描 + Delta主记忆 + 短卷积) [R1,R3,R4,R11]
        └─▶ v4.8 (MEM永久头 + WRITE学习头分化, 66c16d9)
              └─▶ v5.2 / v5.3 (恒开门 + per-token β, 5b3e866)
                    ├─▶ v53r (λ锚定, 67243d2)
                    ├─▶ v53v / v53q [负: 证 v=k̂ 承重墙, b6b2e03]
                    ├─▶ v53w / v53wr (kv192 宽键, 5162169) ──▶ v53g [负, f121ae7]
                    │     ├─▶ v53r0 / v53og [负: 读出侧消融, 941a893]
                    │     └─▶ v53k / v53kr (kv256, 8d5a4eb) ──▶ v53v384 [负, 7d8691a]
                    │           └─▶ v53e2 (104.7M等规模, 27f9422) + v53d7 (7层因子化, 03f76c0)
                    │                 └─▶ ASH-F1 (v53f1, 105.8M, 0ff35a2; SFT+GRPO 0129a81)
                    │                       └─▶ DMDA 双记忆 (v53dm, 5df81e0 → c3fb7c1)
                    │                             └─▶ v53dme (105.18M等规模, 1d73f30 → b5a3bc7)
                    │                                   ├─▶ v53dmg / v53dmep [负, 318626b / 9c54d89]
                    │                                   └─▶ v53dms (侧记忆门控衰减 [R2], 8139d3e → 9840a57)
                    │                                         ├─▶ v53dmh [负: 混合头, 95f5b72]
                    │                                         ├─▶ v53dml / v53dmq [负: LoomFormer移植 [R7], 4b0a922]
                    │                                         ├─▶ v53dsk (侧记忆移位) & v53dsb [负: 双移位干扰, 23a460d]
                    │                                         └─▶ ★ v53dmk (MEM永久头移位写入, 889fcb5 → 52e938c)
                    │                                               └─▶ v53dmn (NOPE-1 去位置编码 [R6], 57ddba0)
                    │                                                     └─▶ v53dx (LEAN-1 5层去①通道, 39942a6)
                    │                                                           └─▶ ★ v53dy (LEAN-2 满秩嵌入, 7e337c4; TF5提速 b8163f0)
                    │                                                                 ├─▶ dyR (复现种子2025, 噪声尺子0.087, 2d3d0da)
                    │                                                                 ├─▶ v53dz/zc (SM-1) & v53dw/zd (SM-2) [负, 6a3b92b / 4242522]
                    │                                                                 ├─▶ v53dyi [中性: MEM身份占比0.5, 67da290]
                    │                                                                 ├─▶ v53dy4 [中性: MEM 3→4头, 1bfe707]
                    │                                                                 ├─▶ ★ v53dye (EST v1: 2g 4096槽, e553194) [R5]
                    │                                                                 │     └─▶ ★★ v53dye2 (带标签 2g+3g 16384槽, 384KB状态, 7f1ed71) [R5]
                    │                                                                 └─▶ ★★★ v53dye3 (dy + 输出端 EST-PTR 直通指针, fa9c291 → fa800bb) [R5] [全仓召回第一: +1.246, 长度-0.45%, 141ms]

[独立公平基线] FAIR-1: full_gdn_bs32_160k (官方 FLA GDN [R1,R2], 106.29M, bs32×160k, 906c212)
  └─▶ GM-1 (gdnm: GDN + MEM旁路, 0598112) [负]
        └─▶ GM-2 (gdnm2: + 读出RMS归一, 7c31884) [负]
              └─▶ ★ GM-3 / GM-3R (gdnm3: + MEM身份占比0.5, da3a94c / ab6cb7d) [成立: 两种子+0.117]
                    └─▶ GM-4 (gdnm4: 身份占比0.35, 5a5944d) [中性: +0.113]
  └─▶ ★★ GM-5 (gdnm5: GDN + 带标签双头EST, 去线性MEM, 继承自 dye2 + GDN, e324e0c) [首次三全超越: LM-0.97%, 召回+0.444]
  └─▶ ★★★ GM-6 / GM-6R (gdnm6: 纯GDN + 输出端上下文连击直通指针 EST-PTR, 1e464af → 2f09576 / 534f80e) [R2,R5] [两种子铁证: LM-2.29%, 长度-1.59%, L2048=5.99, 召回+0.969(差0.016), 134ms]
        └─▶ OpenASH-SSD Phase 1 (GM-6 + S-EST 0→50M→200M→1B, 60e7f17 → bcbac19) [负/工程验证: 显存恒定+0.23GB, 50M -2.23%, 344M语料下200M/1B过拟合, 10B冷NVMe 16.7ms]
        ├─▶ OpenASH-SSD Phase 2 v1 (CM-MoE E=0→4→16→64, a469836 → 91c4583) [系统突破/缩放未过: 4.94B冷NVMe 0.76GB显存 52.4tok/s 零I/O停顿; 1/E门控扼杀缩放]
        ├─▶ OpenASH-SSD Phase 2 v2 (等FLOPs拆分 + Sigmoid门控, E=0→4→16, 418ada1 → 本次提交) [负: 门控被梯度关死(0.029), cm2_4 +3.76%, 链手动终止]
        └─▶ OpenASH-SSD Phase 2 v3 (等FLOPs拆分 + Top-1有界门控 w∈[0.75,1.25] + z-loss, E=0→4→16→64, 本次提交发射) [进行中]

[独立上游算子线] OpenASH ① 通道衰减最大值扫描 ─▶ FLA PR #1706 (fla/ops/decay_max_scan/, [R1,R11])
  └─▶ 上游提交 bc187bf0 → e39a757 → 9e1d72f → 13ff1e0 (H100 CI 22/22 success, 归档 6854522 / a0623b0)
```

---

## 四、逐版本完整依赖、溯源与实测总表

> **口径声明（重要）**：
> 1. **FAIR-1 撤回声明（`906c212`，2026-12-08）**：在 FAIR-1 之前，GDN 基线沿用旧 `bs16` 配方（`GDN@160k / GDN@320k`），比公平配方（`bs32` 同数据顺序 `full_gdn_bs32_160k`）差 13%–15%。因此 `dms@160k`、`dmk@160k` 对旧 `GDN@320k` 的「LM 胜过 GDN」声明已于 `906c212` **明码撤回**；**自 FAIR-1 起全部跨架构对比统一以 `full_gdn_bs32_160k`（LM `6.84@384` / `6.08@2048`，召回五 gap 均值 `+0.771`）为唯一标尺**。
> 2. **判据主次（`2300bfa`，2026-12-11）**：以**配对等规模（≤ 106.29M）召回 gain 差（fresh − repeat CE）**为主判据，ppl 列为参考项；同时在 GM 线保留 `verdict_fair.py` 的 LM + 长长度 + 召回三全口径同步记录。

### 4.1 Gen 0：概念验证（Cummax 无 Softmax 初代）

| 版本 / `arch` | 直接父本 | 外部依赖 | 核心改动 | 参数量 | 关键 Commit SHA | 结论与关键结果 | 入口 / 归档 |
|---|---|---|---|---:|---|---|---|
| **OpenASH v1 (85M)** | 原创起点 | `[R8,R10,R12]` | 纯 `torch.cummax` + 多项式混合替代 softmax，O(1) 跨块状态，2D/3D 代理词表；Pretrain→SFT→DPO→GRPO | 84.93M | `ee5dc0f` (2026-05-15) | 概念验证成立；C-Eval 5-shot：SFT 23.11% / DPO 22.88% / GRPO **26.82%** | `open_ash.py`, `README.md`, `ceval_results_*.json` |
| **OpenASH v2** | OpenASH v1 | `[R12]` | 外推分析与结构重构 | ~85M | `7bb0254` (2026-06-05) | 过渡版本，引出 v3 三通道状态架构 | `open_ash_v2.py`（历史分支）, `experiment_extrap_analysis/` |

### 4.2 Gen 1：三通道线性注意力探索（v3.5 – v5.3 / ASH-F1）

| 版本 / `arch` | 直接父本 | 外部依赖 | 核心改动 | 参数量 | 关键 Commit SHA | 结论与关键结果 | 入口 / 归档 |
|---|---|---|---|---:|---|---|---|
| **v3.5 / v3.7** | v2 | `[R1,R3,R4,R9,R11]` | ① 输入依赖衰减最大值扫描 + ② KV/Delta 主记忆通道 + 短卷积 | ~101M | 详见 `REPORT_v35.md` | 确立三通道骨架与 `open_ash_v3.py` 统一底座 | `open_ash_v3.py`, `triton_ops.py` |
| **v4.8 (`v48`)** | v3.7 | `[R1,R3]` | 主记忆头组分化：3 个零衰减永久 MEM 头（`g=0, β=1`）+ 5 个学习衰减 WRITE 头 | ~117M | `66c16d9` (2026-11-12) | 确立头组分化核心 | `open_ash_v3.py`, `train_ab.py` |
| **v5.2 / v5.3 (`v52`, `v53`)** | v4.8 | `[R1,R3,R9]` | 移除 `kv_gate` 门阻断（恒开门 RMS 直连）+ per-token β | 117.4M | 实现 `13bf815` → 判读 `71b7388` / `5b3e866` | **正结果**：40k full epoch `11.09@384`，全 7 长度胜 v37 与 Transformer（−24%~−76%） | `train_ab.py`, `REPORT_v35.md` |
| **v53r** | v53 | `[R1,R3]` | `kv_beta_w` 温和锚定 `λ=3e-6` | 117.4M | 实现 `95eece7` → 判读 `67243d2` | **正结果**：LM 优化稳定器，确立标准 `anchor_lambda=3e-6` | `train_ab.py` |
| **v53v / v53q** | v53 | `[R1,R3]` | 独立值投影（非对称写入 `v ≠ k̂`）/ 查询归一化 | 120.9M | 实现 `9f1ba85` → 判读 `b6b2e03` | **负结果（核心定律）**：破坏 `v=k̂` 对称写入导致召回灾难性崩塌，确立「`v=k̂` 是承重墙」 | `train_ab.py`, `REPORT_v35.md` |
| **v53w / v53wr** | v53r | `[R1,R3]` | 宽键 `kv_dim=192`（96 身份 + 96 学习扩展）+ 锚定 | 126.7M | 实现 `2101908` → 判读 `ae2e808` / `5162169` | **正结果**：40k `10.12@384`（−8.7% vs v53），验证状态容量杠杆 | `train_ab.py` |
| **v53g** | v53w | `[R2]` | 主记忆加 GDN 式输入调制衰减 | 126.7M | 实现 `4808192` → 判读 `f121ae7` | **负结果**：召回无增益且 LM +3.0%，关闭（后续在侧记忆上成功） | `train_ab.py` |
| **v53k / v53kr** | v53wr | `[R1,R3]` | 宽键推至 FLA kernel 上限 `kv_dim=256` + 锚定 | 133.1M | 判读 `f1d04f9` / `8d5a4eb` | **正结果**：40k `9.58@384`；确认 FLA kernel 硬限 `K ≤ 256`（`65f9d9b`） | `train_ab.py` |
| **v53e2 / v53d7** | v53kr | `[R1,R3]` | 严格等规模（≤ 106.3M）：6 层满秩 `104.7M` / 因子化嵌入换 7 层 `102.9M` | 104.7M / 102.9M | 判读 `27f9422` / `03f76c0` | **中性/等规模里程碑**：`e2` `9.98@384`；`d7` 证实「因子化换 7 层是等价交换」 | `train_ab.py` |
| **v53r0 / v53og / v53v384** | v53w / v53kr | `[R1,R2]` | 切除 `aux` 读出 / 移植 GDN `g_proj` 输出门 / 扩值维 `V=384` | 126.7M–139.6M | 判读 `941a893` / `7d8691a` | **负/中性**：`aux` 读出是无操作（为后来 LEAN-1 删除铺路）；`g_proj` 与 `V=384` 无效 | `train_ab.py` |
| **ASH-F1 (`v53f1`)** | v53e2 + v53d7 | `[R1,R8,R10]` | 等规模融合版（7 层因子化 + kv240）+ SFT + GRPO 验收 | 105.8M | 预训练 `0ff35a2`；验收 `ab1c563` / `38b70cc` / `0129a81` | **正结果**：40k `9.85@384`；C-Eval SFT 24.08% → GRPO 25.36% → 续训 **26.56%** | `train_ab.py`, `REPORT_v35.md` |

### 4.3 Gen 2：DMDA 双记忆与移位写入（`dm` → `dme` → `dms` → `dmk` → `dmn`）

| 版本 / `arch` | 直接父本 | 外部依赖 | 核心改动 | 参数量 | 关键 Commit SHA | 结论与关键结果 | 入口 / 归档 |
|---|---|---|---|---:|---|---|---|
| **v53dm (`dm_v2`)** | `v53f1` | `[R1,R3]` | 引入并行内容寻址**侧记忆（DMDA：4 头 × 96 维 Delta 规则）** | 111.2M | `5df81e0` → 双写 bug 审计 `c084ea4` → 干净版 `4e0e163` / `c3fb7c1` | **正结果**：40k `9.48@384`，双记忆分工成立 | `open_ash_v3.py`, `train_ab.py` |
| **v53dme** | `v53dm` | `[R1,R3]` | 裁 FFN 对齐严格等规模（105.18M）；升至 80k 步 | 105.18M | 40k `1d73f30`；80k `b5a3bc7` / `d547fb6` | **阶段里程碑**：40k `9.50@384`，80k `8.20@384`；暴露 L=2048 长度外推回升问题（`1052313`） | `train_ab.py`, `REPORT_v35.md` |
| **v53dmg / v53dmep / dme-T1024** | `v53dme` | `[R1,R3]` | 深度分层衰减先验 / 位置条件递推 / 长窗 T=1024 训练 | 105.18M | `318626b` / `9c54d89` / `7b77404` | **负结果**：均未通过预注册守门；确立「长窗训练在固定 token 下只是位置重分配」 | `train_ab.py` |
| **v53dms** | `v53dme` | `[R1,R2,R3,R8]` | **侧记忆升级为 GDN 式输入调制门控衰减**（`dm_gate=True`）+ O(1) 侧记忆解码线程化 | 105.20M | 实现 `0a03581` → 40k `8139d3e` → 80k `9840a57` → 解码 `0620000` → 验收 `b14be71` | **正结果**：消除 L=2048 回升（@2048 −6.4%）；O(1) 解码 argmax 一致 99.6%，恒定 14.01 MB；代价是召回回退；对旧 bs16 GDN@320k 的 LM 胜负已于 `906c212` 撤回 | `open_ash_v3.py`, `train_ab.py` |
| **v53dmh / v53dml / v53dmq** | `v53dms` | `[R1,R2,R7]` | 混合侧记忆（2 门控 + 2 永久）/ 移植 LoomFormer `[R7]` 动态读端口与查询归一化 | 105.20M | `1b70959`→`95f5b72`；`4b0a922` | **负结果**：40k 领先在 80k 反转；单旋钮端口移植关闭 | `train_ab.py` |
| **v53dsk / ★ v53dmk** | `v53dms` | `[R1,R2,R3,R8,R10]` | **移位写入 + 查询绑定**（`kv_shift=True`：MEM 永久头写「上一位置键 → 当前键」，查当前键）+ 解码携带 `k_prev` | 105.20M | 预注册 `f4d5e07` → 80k `889fcb5` → 解码 `0b0630c` → 160k `52e938c` → 架构图 `1899d48` → 验收 `8809445` / `bcdf0ef` | **召回核心突破**：对公平配方 GDN 召回领先 **+0.312（5/5）**（对 dms +0.31–+0.46）；**注**：原对旧 bs16 GDN@320k 的 LM 胜负已于 `906c212` 撤回，对公平配方 GDN 的 LM 差 +9%–+16% | `open_ash_v3.py`, `v35_release/results/longrange_results_recall3_dmk.json` |
| **v53dsb** | `v53dmk` + `v53dsk` | `[R1,R2,R3]` | 主记忆 MEM 头与侧记忆同时移位 | 105.20M | 预注册 `0b0630c` → 判读 `23a460d` | **负结果**：双移位互相干扰而非叠加，低于 `dmk` 0.11–0.37，关闭 | `verdict_recall4.out` |
| **v53dmn (NOPE-1)** | `v53dmk` | `[R1,R2,R3,R6]` | 去掉输入端位置编码（`no_pos=True`，受 NoPE `[R6]` 启发） | 103.62M | 判读 `57ddba0` (2026-12-07) | **正结果**：L=2048 外推显著改善，三条判据全过；成为 LEAN 系列直接父本 | `verdict_nope.out`, `longrange_results_nope_dmn.json` |

### 4.4 Gen 3：精简提速主干 LEAN / `dy` 家族与公平配方基线（FAIR-1）

| 版本 / `arch` | 直接父本 | 外部依赖 | 核心改动 | 参数量 | 关键 Commit SHA | 结论与关键结果 | 入口 / 归档 |
|---|---|---|---|---:|---|---|---|
| **v53dx (LEAN-1)** | `v53dmn` | `[R1,R2,R3,R11]` | `lean=True`：砍掉 ① 衰减最大值通道与 `aux` 读出，改 5 层 × 键宽 256，省下参数全给 FFN（56.1M） | 105.67M | 预注册 `d66a837` → 判读 `39942a6` | **正/过渡**：提速 −25.5%（158 ms vs dmn 212 ms），三判据过线但 LM +1.63% 略软 | `verdict_lean.out` |
| **★ v53dy (LEAN-2)** | `v53dx` | `[R1,R2,R3,R11]` | 因子化词嵌入 → **满秩 768 维词嵌入**（FFN 调整为 42.8M）+ TF5 融合算子提速 | 105.49M | 预注册 `dfbab5a` → 判读 `7e337c4` → TF5 提速 `b8163f0` | **OpenASH 新实验底座**：步速追平 GDN（123.5 vs 122.0 ms，训练累计 146 ms）；对公平 GDN 召回 **+0.285（5/5）**；LM 8.16@384 | `verdict_lean2.out`, `open_ash_v3.py` |
| **★ FAIR-1 公平配方基线 (`gdn`)** | 官方 FLA GDN | `[R1,R2,R9]` | **唯一对照标尺**：`full_gdn_bs32_160k`，bs32 × 160k = 1.966B tokens，span 种子 23 | 106.29M | 预注册 `814e6d3` → 判读 `906c212` | **确立标尺并撤回旧胜负**：LM **6.84@384 / 6.08@2048**，召回五 gap `1.374/1.375/0.707/0.417/-0.017`（均值 `+0.771`），128 ms/步 | `baseline_fla.py`, `verdict_fair.py` |
| **v53dz/zc (SM-1) & v53dw/zd (SM-2)** | `v53dy` | `[R1,R2]` | 扩大侧记忆（6×256 / 4×256）并缩 FFN + 只缩 FFN 对照臂 | 105.50M | `865b377`→`6a3b92b`；`e81152a`→`4242522` | **负结果**：两档均净亏，证实三通道 LM 瓶颈在主记忆 `v=k̂` 本身，关闭侧记忆扩容线 | `verdict_sm.out`, `verdict_sm2.out` |
| **dyR (`v53dy`, seed 2025)** | `v53dy` | `[R1,R2]` | `v53dy` 复现种子（`--init_seed 2025`），量定种子噪声尺子 | 105.49M | 预注册 `2e86812` → 判读 `2d3d0da` | **复现成立**：召回 **+0.198（5/5）**；两种子均值 **+0.242**；确立种子噪声尺子 **`0.087`** | `verdict_dys.out` |
| **v53dyi** | `v53dy` | `[R1,R2]` | 把 GM-3 的 `mem_identity_share=0.5` 搬进 `dy` | 105.49M | 预注册 `6c43c83` → 判读 `67da290` | **中性（不劣未改良）**：召回 +0.264（对 dy −0.022，落在种子噪声内） | `verdict_dyi.out` |
| **v53dy4** | `v53dy` | `[R1,R2]` | MEM 永久头 3 → 4（WRITE 5 → 4） | 105.49M | 预注册 `654aa2c`/`78dc08c` → 判读 `1bfe707` | **中性（不劣未改良）**：召回 +0.244（对 dy −0.041，对双种子 +0.002）；证明头数不是有效杠杆，取消 dy5 | `verdict_dy4.out`, `diagrams/dy4_architecture.svg` |

### 4.5 Gen 4：精确槽位转移表 EST 家族（`dye` → `dye2`）

| 版本 / `arch` | 直接父本 | 外部依赖 | 核心改动 | 参数量 | 关键 Commit SHA | 结论与关键结果 | 入口 / 归档 |
|---|---|---|---|---:|---|---|---|
| **召回瓶颈诊断** | `v53dy` | — | 只读诊断：剥离键漂移 vs 线性叠加冲淡 + 理想读出反事实 | 105.49M | `5a5944d` / `78dc08c` (2026-12-12) | **关键定位**：键漂移可忽略，瓶颈是线性叠加冲淡；理想读出可将 gap 384 从 +0.34 抬到 +2.43 | `diag_dy_recall.py`, `diag_dy_oracle.py` |
| **★ v53dye (EST v1)** | `v53dy` | `[R1,R2,R5,R12]` | 每层加精确槽位转移表（`est_head=4096`：2-gram 哈希 → 96 维身份码 → 零初始化 `est_W` 进残差） | 105.86M (99.6%) | 草案 `c91bb44` → 预注册 `0365564` → 判读 `e553194` | **大胜（两条主判据全成立）**：对 GDN 召回 **+0.629（5/5，gap 384 +0.929）**，对 dy **+0.344**（近 4 倍噪声）；150 ms/步；不伤 LM；机制读数暴露 12%–18% 非重复误报瓶颈 | `est_table.py`, `verdict_dye.out`, `diag_est.out` |
| **★★ v53dye2 (EST v2)** | `v53dye` | `[R1,R2,R5,R12]` | **带精确 64 位标签校验的双头 EST（`est_tagged=(16384,(2,3))`：2g+3g，全网共享只存 `tag+token_id`，状态 384 KB）** | 106.23M (99.94%) | 预注册 `14e0263` → 判读 `7f1ed71` | **压倒性突破**：对 GDN 召回 **+0.935（5/5，gap 128/256/384 全超 +1.00，gap 384 达 1.413 超 GDN 在 gap 32 的 1.374）**；超 `dye` **+0.306**（3.5 倍噪声）；156 ms/步；3-gram 误报压低 10 倍至 1.8% | `est_table.py`, `verdict_dye2.out`, `diag_est2.out` |
| **★★★ v53dye3 (OpenASH+PTR)** | `v53dy` + `GM-6` `EST-PTR` | `[R1,R2,R5,R12]` | **把输出端直通词表指针 `EST-PTR`（24,898 参数，384 KB 状态，零层内开销，全 O(1) 增量解码）搬回 `dy`** | **105.52M (99.27%)** | 预注册 `fa9c291` → 判读 `fa800bb` (2026-12-13) | **全仓库最高召回纪录**：对 GDN 召回 **+1.246（5/5，gap 384 +1.899，top-1 74.4%）**；对 `dy` **+0.961**（11 倍噪声）；超 `dye2` **+0.311**、超 GM-6 **+0.285**；训练期 LM 优 `dy` **−4.90%**，长度外推首次反超 GDN（**−0.45%**），**141 ms/步**快于原版 `dy`；独立因果审计 10/10 逐位 PASS | `open_ash_v3.py`, `verdict_dye3.out`, `diag_est3.out`, `audit_dye3_causality.out` |

### 4.6 Gen 5：GM 线——GDN 主干 + OpenASH 记忆 / EST / 直通词表指针（`GM-1` → `GM-6`）

| 版本 / `arch` | 直接父本 | 外部依赖 | 核心改动 | 参数量 | 关键 Commit SHA | 结论与关键结果 | 入口 / 归档 |
|---|---|---|---|---:|---|---|---|
| **GM-1 (`gdnm`)** | FAIR-1 GDN + `v53dy` MEM | `[R1,R2,R3]` | 官方 FLA GDN 主干 + OpenASH 3×MEM 旁路（未归一读出） | 106.01M | 预注册 `d4eacb4` → 判读 `0598112` | **负结果**：LM 持平 GDN（−0.03%），但召回 −0.037 未领先；定位到读出幅值过小 | `baseline_gdn_mem.py`, `verdict_gm.out` |
| **GM-2 (`gdnm2`)** | `gdnm` | `[R1,R2,R3]` | MEM 读出改为 OpenASH 口径 RMS 归一 + 门控 | 106.01M | 预注册 `1aa95b9` → 判读 `7c31884` | **负结果**：LM −1.10%，召回仅 +0.054 未过 +0.10 线；留出「键里身份段能量仅 0.5%」线索 | `baseline_gdn_mem.py`, `verdict_gm2.out` |
| **★ GM-3 / GM-3R (`gdnm3`)** | `gdnm2` | `[R1,R2,R3]` | 强制 MEM 键中身份段占 50% 能量（`identity_share=0.5`）+ 复现种子 2025；附融合键加速 `gdn_mem_fast.py` | 106.01M (99.7%) | 预注册 `e81152a` → 判读 `da3a94c`；复现 `0e2e244`→`ab6cb7d`；融合 `2e86812` | **成立（小幅领先）**：LM 持平 GDN（−2.08% / −1.13%）；召回种子 1 **+0.146**、种子 2 +0.087，合并 **+0.117（10/10 为正）**；150–155 ms/步 | `baseline_gdn_mem.py`, `gdn_mem_fast.py`, `verdict_gm3.out`, `verdict_gm3s.out` |
| **GM-4 (`gdnm4`)** | `gdnm3` | `[R1,R2,R3]` | 身份段能量占比 0.5 → 0.35（按预注册扫描规则选定） | 106.01M | 预注册 `12d644f` → 判读 `5a5944d` / `78dc08c` | **中性（成立未改良）**：召回 +0.113（5/5）与 GM-3 持平，LM 差约 2% | `verdict_gm4.out`, `verdict_gm4_extra.out` |
| **★★ GM-5 (`gdnm5`)** | FAIR-1 GDN + `v53dye2` | `[R1,R2,R5,R12]` | **去掉线性 MEM 旁路**（省 7.9M 参数与 +22 ms），改接 `v53dye2` 同款带标签 2g+3g EST（复用 GDN 词嵌入 → 逐层 `768→96→768`；保留 95.3% FFN） | **106.29M (100.00%)** | 预注册 `530ec0b` → 判读 `e324e0c` (2026-12-13) | **里程碑（首次三全超越 GDN）**：`verdict_fair` 三条全成立——**LM −0.97%**（bench `@384` **6.83** vs 6.84）、**长度 +0.69%**、**召回 +0.444（5/5，gap 384 +0.689）**；超 GM-3 **+0.327（近 4 倍）**；**141 ms/步**；状态仅 +384 KB；机制读数暴露 96 维瓶颈 | `baseline_gdn_mem.py`, `verdict_gm5.out`, `verdict_gm5_extra.out`, `diag_gm5.out` |
| **★★★ GM-6 / GM-6R (`gdnm6`)** | FAIR-1 GDN + `GM-5` 诊断 | `[R1,R2,R5,R12]` | **纯官方 GDN 主干零层内改动**（保留 98.4% FFN）+ **输出端直通词表指针 `EST-PTR`**（仅 24,898 参数：看 `[h_t, hit2/3, agree, gap2/3, 因果四步连击分 streak2/3]` 直接 `scatter_add` 到最多 2 个命中 logit）；两种子（2024 / 2025）复现 | **105.95M (99.68%)** | 预注册 `1e464af` → 种子 1 `2f09576`；复现 `c7d0066` → `534f80e` (2026-12-13) | **全仓库综合第一（两种子铁证）**：两种子合并 **LM 末 7 点 −2.29%**（−2.45% / −2.12%）、**长度 −1.59%**（种子 2 bench `@2048` **5.99** 破 6.0、远端赢 **10/10** 桶）、**召回 +0.969（10/10，+0.961 / +0.977，种子差仅 0.016，gap 384 +1.515）**；**134–135 ms/步**；因果审计 10/10 逐位 PASS；真实权衡：`@64/@128` 短窗略高 +2.5%–3.8%，`@512..@2048` 全线反超 | `baseline_gdn_mem.py`, `est_table.py`, `verdict_gm6.out`, `verdict_gm6s.out`, `verdict_gm6s_extra.out`, `diag_gm6.out`, `audit_gm6_causality.out` |
| **OpenASH-SSD Phase 1 (`S-EST`)** | `GM-6` (`gdnm6`) | `[R1,R2,R5,R12]` | 固定 106M 显存骨干 + 主机 RAM/NVMe 常驻多尺度稀疏表（2g×2+3g×2，`0 → 50M → 200M → 1B`）+ Layer 1 上下文门控融合 + `O_DIRECT` 异步预取 | 106M → **1.11B**（GPU 仅 106.3M） | 预注册 `60e7f17` → 判读 `bcbac19` (2026-12-13) | **负结果（四判据过二缺二）**：显存恒定（1.11B 仅 +0.23 GB）与召回不受损（−0.044）成立；**50M 降 −2.23%**（7.30 vs 7.46），但 344M 单轮语料下 200M（−1.42%）/ 1B（−0.67%）尾部过拟合（12k 步前 1B 曾单调最优 −3.8%）；`O_DIRECT` 冷盘 1B（2 GB）16.52 ms / 10B（20 GB）16.71 ms（相对 13.85 ms 增 +19%–21%，属固定调用开销） | `s_est_table.py`, `gdn_sest.py`, `verdict_sest_scale.out`, `bench_ssd_prefetch.json`, `v35_release/results/sest_scale_metrics.json` |
| **OpenASH-SSD Phase 2 v1 (`CM-MoE`)** | `GM-6` (`gdnm6`) | `[R1,R2,R5,R12]` | 块粘性大专家 `Chunk-Sticky Macro-MoE`（`C=32, Lookahead=16`, `E=0→4→16→64`, 每专家 18.87 MB 连续块, `torch._grouped_mm`）+ 双缓冲冷盘 `O_DIRECT` 异步预加载 | 106M → **710M**（推理测至 **4.94B**，GPU 仅 0.76 GB） | 预注册 `a469836` → 判读 `91c4583`（勘误见 v3 判读） | **系统突破 / 缩放未过（4 判据过 2 缺 2）**：**勘误（2026-12-14）**：v1 表中标为 `ext4_nvme` 的 `/tmp` 实为 `tmpfs` 内存盘，真物理盘应以同表 `win_virtiofs`（`/mnt/e`，4.94B 50.9 tok/s）与 v3 补测 `/var/tmp` ext4（`/dev/sdc`，4.93B **62.4 tok/s** @ 0.69 GB VRAM）为准。质量：`top_w = softmax.max ≈ 1/E` 扼杀大 `E` 信号（`cm_4 −1.17%`, `cm_16 +1.20%`, `cm_64 −0.91%`） | `cm_moe.py`, `train_cm_moe.py`, `bench_cm_ssd.py`, `verdict_cm_moe.out`, `bench_cm_ssd.json`, `v35_release/results/cm_scale_metrics.json` |
| **OpenASH-SSD Phase 2 v2 (`CM-MoE v2`)** | Phase 2 v1 | `[R1,R2,R5,R12]` | 等 FLOPs 拆分（1024 共享 + 1024 大专家）+ 独立 Sigmoid 门控 + 无辅助损失偏置均衡 | 活跃 106.3M（`E=64` 总 701M） | 预注册 `418ada1` → 判读 `26e73ba` (2026-12-14) | **负结果**：Sigmoid 门控在前 4k 步内被梯度关死（`cm2_4` 收尾门控 0.029，`cm2_16` 0.004）；`cm2_4` 完赛 `7.76` 比基线 `7.46` 差 **+3.76%**；链在 `cm2_16` 第 19.8k 步被手动终止（预注册漏设守门，如实记录）。标定：FFN 2016 → 1024 本身代价 +3.8% | `cm_moe_v2.py`, `train_cm_moe_v2.py`, `test_cm_moe_v2.out`, `v35_release/results/cm2_scale_metrics.json`, `cm2_16_partial.log` |
| **OpenASH-SSD Phase 2 v3 (`CM-MoE v3`)** | Phase 2 v2 | `[R1,R2,R5,R12]` | 等 FLOPs 拆分 + Top-1 **有界门控** `w = 1 + 0.25·tanh(logit)` + router z-loss + 无辅助损失偏置均衡 | 活跃 106.3M（`E=16` 247.8M；推理测至 **4.93B**） | 预注册 `26e73ba` → 判读见本次提交 (2026-12-14) | **负结果（质量未过；真物理盘系统补测成立）**：`cm3_16` 完赛 `7.48/6.82/6.58`（打平基线 `7.46/6.82/6.59`，召回 +1.916 vs +1.902）但塌缩至 **3/16 专家**（最大占比 70.7%、熵 0.291）；`cm3_4` 20k 落后基线 +3.2%（`8.03` vs `7.78`）后于 22.5k 因非 ECC 主机 DRAM 瞬态 cache-line 位翻转中断（盘面缓存双 SHA-256 完好 `oob=0`），遂止损未跑 `cm3_64`。真物理盘（`/proc/mounts` 核验 `ext4 /dev/sdc`）冷盘 `O_DIRECT` 异步 **4.93B（9.66 GB）仅 0.69 GB 显存跑 62.4 tok/s**（+13.8%，系 kernel launch 税非 I/O） | `cm_moe_v3.py`, `train_cm_moe_v3.py`, `bench_cm3_real_ssd.py`, `bench_cm3_ssd.json`, `v35_release/results/cm3_scale_metrics.json`, `cm3_4_partial.log` |
| **OpenASH-SSD Phase 3 / UFW-1 (`PKM`)** | `GM-6` (`gdnm6`) | `[R1,R2,R5,R12,R13,R14,R15]` | 语料升级至 `Ultra-FineWeb-zh`（10 分片 5.70B token，2.56B / 208.2k 步配对对比）：稠密 `GM-6` (A) vs **等活跃参数门控乘积键记忆层 PKM** (C，Layer 1..4 缩 FFN 2016→1536 + `512²×512` top-8 + 硅门控 + 严格因果延迟 EMA 白化 + Aux-Loss-Free 子键偏置) | 活跃 **105.99M**（`105,986,182`，等 FLOPs ≤ GDN 106.27M）；总 **642.86M（6.07×）** | 预注册 `3a393d3` → 判读见本次提交 (2026-12-15) | **三条判据过二缺一（质量成立 / 召回待复核 / 单种子）**：2.56B token 配对，C 终点 `20.275 / 18.293 / 18.107` 对 A `21.593 / 19.500 / 19.269`，ppl **−6.10% / −6.19% / −6.03%**，领先幅度随数据量从 −0.92%（0.31B token）单调扩大；BPB `1.3180 → 1.2891`（MiniCPM5-1B-Base `1.0304`）；键 4 层 512/512 活跃、熵 ≥ 0.996；**召回 −0.067 未过 −0.05 线**（五个 gap 同向，小于 0.087 的种子噪声尺子）；C 激活参数比 GM-6 多 0.035%（按发射时 ≤ GDN 口径合规，后续臂以 GM-6 为硬上限）；184 ms/step、峰值显存 16.37 GB。发射前：12 项 CPU 单测全过（`train`/`eval` 逐位因果 `|Δ|=0`）、200 步高 lr 抗塌缩冒烟满活跃、断点续训实测通过（`kill -9` 后 3 分钟从第 60,000 步无损续上） | `spm.py`, `test_spm.py`, `test_spm.out`, `bench_pkm_ssd.py`, `train_ufw.py`, `ufw_data.py`, `eval_bpb.py`, `verdict_ufw1.py`, `ufw_{a,c}.chain_args.sh`, `v35_release/results/bpb_baseline_20261214.out`, `v35_release/results/ufw_a/`, `v35_release/results/ufw_c/`, `verdict_ufw1.out` |
| **CTRL-1 正对照（加宽稠密 FFN）** | `GM-6` (`gdnm6`) | `[R9,R12]` | 纯 GM-6 仅把 FFN 中间维 2016 → 3072 / 4096，与 CM-MoE 同协议同数据顺序（344M 单 epoch），量出该测试床对「容量」的敏感度；带与 `cm_0` 逐步一致的复现门（初始化 state_dict 哈希已核对相同） | 118.1M / 129.9M | 预注册 `a2fd2de` → 判读见本次提交 (2026-12-15) | **判为「容量敏感」，与预判（−0.5% ~ −1.5%，偏不敏感）相反**：`ctrl_4096` 终点 `7.247` 对基线 `7.457`（**−2.82%**，三长度均值 −3.02%），`ctrl_3072` −0.86%；领先在 16k–24k 步最大（约 −4.1%）后于退火末段收窄，呈数据受限迹象；复现门与 `cm_0` 逐位相同。含义：CM-MoE 三代的「没赢」是机制失败；344M 可作 ≥3% 效应的筛查场（每臂 1.2–1.4 小时）。同次提交记录目标重定标：以 Qwen4-35B-A3B（35B MoE + 20B n-gram 表，BF16 约 113 GB）为标尺，首要目标改为「等算力下赢过稠密 FFN」 | `train_dense_ctrl.py`, `chain_dense_ctrl.sh`, `verdict_dense_ctrl.py` |
| **UFW-W（Ultra-FineWeb 上的加宽稠密对照）** | `GM-6` (`gdnm6`) | `[R12,R15]` | 稠密 GM-6 的 FFN 2016 → 4096（129.9M），与 UFW-A 同协议同数据顺序，各 2.56B token；用来把 PKM 的领先换算成算力口径 | 129.9M | 预注册 `2e31ceb` → 判读见本次提交 (2026-12-16) | **与 PKM 打平**：终点 `20.290 / 18.334 / 18.112`（−6.03% / −5.98% / −6.01%），BPB `1.2898`（PKM `1.2891`）→ PKM 的 5.37 亿值参数≈ +22.6% 稠密算力；召回 −0.068（PKM −0.067，纯稠密臂同样出现 → 召回下降是容量变大的共性，非 PKM 特有）；预判（−3% ~ −5%）再次偏低 | `ufw_w.chain_args.sh`, `ufw_compare.py`, `v35_release/results/ufw_w/` |
| **UFW-C2（UFW-1 第二种子）** | UFW-1 (`PKM`) | `[R1,R2,R5,R12,R13,R14,R15]` | 与 `ufw_c` 仅初始化种子不同（2025），数据顺序相同 | 活跃 105.99M；总 642.86M | 预注册 `d9b31ca` → 判读见本次提交 (2026-12-16) | **质量两种子复现成立**：−5.18%（三长度均值 −5.17%），与第一种子 −6.10% 相差 0.92 个百分点，两种子均值 −5.64%；BPB `1.2942`；召回 −0.075（与第一种子 −0.067、稠密加宽 −0.068 一致 → 容量共性）；种子噪声标定约 ±0.5 个百分点 | `ufw_c2.chain_args.sh`, `verdict_ufw1_c2.out`, `v35_release/results/ufw_c2/` |
| **UFW-S256（规模效应第一步：表 ÷4）** | UFW-1 (`PKM`) | `[R1,R2,R5,R12,R13,R14,R15]` | `n_side` 512 → 256（4 层共 134.2M 值参数 = C 臂的 1/4），其余同 `ufw_c` | 活跃 105.72M；总 239.9M | 预注册 `d9b31ca` → 判读见本次提交 (2026-12-16) | **表大小有用、未饱和**：终点 `20.846 / 18.858 / 18.638`（−3.46%），与 C 的 −6.10% 相差 **2.64 个百分点**（预注册线 1.5）；BPB `1.3035`；召回 −0.025（在 −0.05 线内；降幅随容量变小）；小表增益从 12.5 万步起走平；预判（−4.5% ~ −5.8%）再次偏离。三档读数：134M −3.46%；537M −6.10% / −5.18% | `ufw_s256.chain_args.sh`, `v35_release/results/ufw_s256/` |
| **UFW-B640（规模效应第二步：表 ×1.56）** | UFW-1 (`PKM`) | `[R1,R2,R5,R12,R13,R14,R15]` | `n_side` 512 → 640（838.9M 值参数），FFN 1536 → 1504 以满足「活跃参数 ≤ GM-6」（实测 105,822,342） | 活跃 105.82M；总 944.7M | 预注册 `002fd0c` → 判读见本次提交 (2026-12-17) | **再大一档更好**：终点 `20.065 / 18.078 / 17.922`（**−7.08%**，三长度均值 −7.12%），比同种子 C 多领先 **0.97 个百分点**（预注册线 0.4）；BPB `1.2851`；召回 −0.043；峰值显存 20.01 GB；预判（−6.3% ~ −7.2%）首次命中。四档阶梯单调：134M −3.46% / 537M −5.64% / 839M −7.08%，斜率约每翻一倍 −1.1 ~ −1.3 个百分点，未见饱和 | `ufw_b640.chain_args.sh`, `ufw_ladder.py`, `v35_release/results/ufw_b640/`, `v35_release/results/scale_ladder_20261217.out` |
| **UFW-E16 / UFW-B800（规模效应第三步）** | UFW-1 (`PKM`) | `[R1,R2,R5,R12,R13,R14,R15]` | E16：值表 Adam 矩改存 bf16 的等价性检验（与 C 逐项相同，只跑到 25k 步）；B800：`n_side` 800（1,311M 值参数 = 2.44 × C），矩 bf16，FFN 1472（活跃 105,691,270，符合 ≤ GM-6） | 活跃 105.69M；总 1,416.4M | 预注册 `e729859` (2026-12-17) | **E16 通过**（与 C 同种子同数据顺序，20k / 25k 步读数差 0.15 / 0.08 个百分点，线 0.5）；**B800 再大一档更好**：终点 `19.932 / 17.940 / 17.784`（**−7.69%**，三长度均值 −7.80%），比同种子 C 多领先 **1.59 个百分点**（线 0.8）；BPB `1.2816`；峰值显存 20.46 GB。**五档阶梯单调**：134M −3.46% / 537M −5.64% / 839M −7.08% / 1,311M −7.69%，但最后一段每翻一倍约 0.95 个百分点（此前 1.1–1.5）；按参数算 PKM 值参数的效率约为稠密 FFN 参数的 1/40——价值在不占激活参数与算力、可放盘，不在省参数 | `ufw_e16.chain_args.sh`, `ufw_b800.chain_args.sh` |
| **真实解码实测（PKM 值表放盘）** | UFW-1 (`PKM`) | `[R1,R12]` | `pkm_infer.py`：预填充 + 带状态逐 token 解码（FLA Cache 递归状态 + EST-PTR 指针状态），值表放显存 / 主机内存 / SSD（`O_DIRECT`） | B800 1.42B（活跃 105.7M） | 见本次提交 (2026-12-18) | **14.2 亿参数模型值表全放 SSD、显存 0.51 GB，真实解码 39–42 tok/s**（值表在内存 / 显存 53–55 tok/s，SSD 慢约三分之一）；三种来源生成序列完全相同；全精度下逐步解码对整段前向 argmax 256/256 | `pkm_infer.py`, `v35_release/results/pkm_infer/` |
| **UFW-N200（换盘上放的东西：n-gram 表）** | `GM-6` (`gdnm6`) + 阶段一 `S-EST` | `[R1,R2,R5,R12,R15]` | S-EST 2.0 亿参数（1,562,500 行 × 128，主机内存；每 token 读 4 行）+ Layer 1 融合；第 1 层 FFN 2016 → 1824 以满足「活跃参数 ≤ GM-6」（105,900,158）；数据为阶段一的 7.4 倍 | 活跃 105.90M；总 305.9M | 预注册 `50d06af` → 判读见本次提交 (2026-12-18) | **有效但先强后弱**：终点 `20.499 / 18.430 / 18.276`（**−5.07%**，三长度均值 −5.24%）；领先从 5k 步的 −8.83% 收窄到终点 −5.07%（PKM 则相反，一路扩大）；BPB `1.2956`；召回 −0.084；阶段一同一张表在 344M token 上只有 −1.42%。参数效率与同尺寸 PKM 相当（约好 0.9 个百分点）。**真实解码**：值表放 SSD（`O_DIRECT`，开算前预取）67–68 tok/s，对放内存 77 tok/s 慢约 12%，显存 0.52 GB；逐步解码须带 2 个 token 的上下文（修掉了阶段一封装在逐 token 解码下的缺陷） | `ufw_n200.chain_args.sh`, `gdn_sest.py`, `s_est_table.py`, `v35_release/results/ufw_n200/` |
| **UFW-A10 / UFW-P10（骨干加深一倍）** | `GM-6` (`gdnm6`) + UFW-1 (`PKM`) | `[R1,R2,R5,R12,R13,R14,R15]` | A10：GM-6 配方 10 层（176,538,810 活跃参数）；P10：A10 + 与 C 臂相同的盘上部分（4 层 PKM，5.37 亿值参数，矩 bf16），PKM 层 FFN 1504（活跃 176,280,770 = A10 −0.146%，10 层骨干初始化与 A10 逐位配对）；数据 2.56B token | A10 176.5M；P10 活跃 176.3M、总 713.2M | 预注册 `6c10285`（P10 的 FFN 由 1536 修订为 1504，见 REPORT）(2026-12-18) | **A10 完成**：比 5 层的 A 低 **12.33%**（`18.931 / 17.030 / 16.855`，三长度均值 −12.51%），BPB `1.2581`，峰值显存 13.39 GB，预判（−12% ~ −18%）命中；**P10 未通过**（2026-12-19 18:03）：终点只比 A10 低 **−0.88%**（三长度均值 −0.81%，判据线 2.0% / 1.5%），BPB `1.2535`——骨干加深一倍后同一份盘上容量的好处从 −5.64% 缩到 −0.88%；预判（−4% ~ −7%）大错。两种解释（骨干替代 / 挂的位置变浅）由 UFW-S10 分开 | `ufw_a10.chain_args.sh`, `ufw_p10.chain_args.sh`, `v35_release/results/ufw_a10/`, `v35_release/results/ufw_p10/` |
| **UFW-S10（10 层骨干上的分散挂法）** | UFW-P10 | `[R1,R2,R5,R12,R13,R14,R15]` | 与 P10 唯一的不同是 4 个记忆层挂第 3、5、7、9 层（间隔一层，含最后一层）；盘上部分不变（5.37 亿值参数，矩 bf16），活跃 176,280,770 | 活跃 176.3M；总 713.2M | 预注册 `72fe087` (2026-12-19) | **通过**（2026-12-20 17:32）：终点 `18.361 / 16.502 / 16.337`（对 A10 **−3.01%**，三长度均值 −3.06%，判据线 2.0% / 1.5%）；与 P10 的差 −2.13 个百分点（线 1.0）→ P10 的失败主因是「挂得太浅」；BPB **`1.2442`**（本项目目前最好）；召回 −0.040；仍约为 5 层骨干增益（−5.64%）的一半。预判 −1% ~ −3% 且「不指望过线」：数值贴边、方向判断错。中断记录：服务重启杀死训练，续训时第 190,000 步的续训档被哈希门误拒（文件完好，系写后读不一致），退回第 180,000 步，损失 18,500 步；已改为写入侧哈希（`afa4b5f`） | `ufw_s10.chain_args.sh`, `v35_release/results/ufw_s10/` |
| **UFW-DA10 / UFW-DS10（数据翻倍：5.13B token）** | UFW-A10 / UFW-S10 | `[R1,R2,R5,R12,R13,R14,R15]` | 9 个分片走满一遍（416,353 步）：DA10 = A10 配方（10 层稠密 176.5M）；DS10 = S10 配方（+ 4 个 PKM 挂第 3、5、7、9 层，5.37 亿值参数） | 同 A10 / S10 | 预注册 `9efcecf` → DA10 判读见本次提交 (2026-12-21) | **DA10 完成**：5.13B token 的 10 层稠密骨干 `17.529 / 15.743 / 15.601`，对 2.56B 的 A10 **−7.40%**（三长度均值 −7.47%），BPB `1.2233`；预判（−10% ~ −14%）高估。写入侧哈希启用后 42 次存档读回 42/42 一致。**DS10 通过**（2026-12-23 07:34）：对同数据的 DA10 `16.675 / 15.011 / 14.875`（**−4.87%**，三长度均值 −4.73%，判据线 2.0% / 1.5%）；与 2.56B 上的 S10（−3.01%）差 −1.86 个百分点 → 数据翻倍后增益「放大」；BPB **`1.2022`**（本项目目前最好；对 MiniCPM5-1B-Base `1.0304` 差约 14%）；召回 −0.005；33.8 小时；预判 −2.5% ~ −4.5% 略偏保守。三杠杆叠加：A 1.3180 → A10 1.2581 → DA10 1.2233 → DS10 1.2022 | `ufw_da10.chain_args.sh`, `ufw_ds10.chain_args.sh`, `v35_release/results/ufw_da10/`, `v35_release/results/ufw_ds10/` |
| **UFW-TA（换分词器：OpenASHVoc2 `u16`）** | UFW-A | `[R1,R2,R5,R12,R15,R16]` | A 配方原封不动（5 层稠密骨干），只把分词器换成 OpenASHVoc2 `u16`（V = 65,536；同一批文本少用 30.7% 的 token）；同样 208,176 步 = 2.56B token，学习率计划长度与 A 相同；**参照臂（标尺），不是候选臂**：模型 171,278,462 参数，比 GM-6 多 61.7%，多出的 65,329,152 全部是词嵌入与输出头 | 参照 171.3M | 预注册 `06c5d06` → 判读见本次提交 (2026-12-23) | **明确负结果**（2026-12-23 17:52）：同一批 512 篇上 BPB `1.4141`，比 A 的 `1.3180` **差 7.29%**（预注册线：低 ≥ 3.0% 才算值得；差 5% 以上记明确负结果）；等 token 下 nats/token 4.5897，打平需要 ≤ 4.2777；163 ms/步、9.45 小时（A 的 1.25 倍）；单次尝试跑完，21 次续训档读回 21/21 一致；预判 −2% ~ −7%，方向也错了。不换分词器。判据原文：同一批 512 篇留出文档（1,289,976 字节）上的 BPB 对 A 的 1.3180 低 ≥ 3.0%（≤ 1.2785）才算「换分词器值得」；ppl 与召回跨分词器不可比，不判读；预判 −2% ~ −7%（把握不大）。发射前核对：10 片重分词共 3,948,159,279 token；抽 600 篇解码比对 0 篇不一致、特殊符号 0 次。代码：`train_ufw.py` / `train_dense_ctrl.py` / `eval_bpb.py` 支持非默认词表，默认路径逐位不变（DA10 回归 BPB 1.2233 一致） | `ufw_ta.chain_args.sh`, `verdict_ta.py`, `train_ufw.py`, `train_dense_ctrl.py`, `eval_bpb.py`, `make_bpb_set_v2.py`, `v2_data_check.py`, `v35_release/results/ufw_ta/` |
| **UFW-DS20 / UFW-DA20（数据再翻一倍：10.26B token）** | UFW-DS10 / UFW-DA10 | `[R1,R2,R5,R12,R13,R14,R15]` | 训练分片 1–9 + 11–19 共 18 片走满一遍（832,731 步，是上一轮的 2.0001 倍）：DS20 = DS10 配方（10 层骨干 + 4 个 PKM 挂第 3、5、7、9 层，5.37 亿值参数）；DA20 = DA10 配方（10 层稠密 176.5M）。**先 DS20 后 DA20**（偏离「稠密先行」，已在 REPORT 明码记录）；新增 `--snapshot_every`（默认行为不变，已实测）控制长跑的权重快照数量 | 同 DS10 / DA10 | 预注册 `3feab7d` → DS20 读数 (2026-12-26) → 配对判读见本次提交 (2026-12-29) | **DS20 完成**（2026-12-26 15:02）：10 层骨干 + 4 个 PKM 在 10.26B token 上 `15.423 / 13.879 / 13.748`，对 51.3 亿 token 的 DS10 **−7.50%**（三长度均值 −7.54%）；BPB **`1.1660`**（本项目目前最好；预判 −5% ~ −8% 与 BPB 1.16–1.18 两项都命中）；在公开阶梯上离 Gemma-3-1B-pt（1.1482）还高 1.55%；单次尝试，68.5 小时，续训档读回 84/84 一致。**配对判据通过（2026-12-29）**：DA20 终点 `16.343 / 14.660 / 14.538`、BPB `1.1909`（对 DA10 ppl@384 −6.76%）；DS20 对 DA20 **−5.63%**（三长度均值 −5.46%），远过 2.0% 的线；趋势 −4.87% → −5.63%，相差 0.75 个百分点，持平；预注册三项预期（−5% ~ −8%、−4% ~ −6.5%、−4.5% ~ −7.5%）全部命中。**真实解码**（2026-12-26）：值表全放硬盘、不开混精度 31.2 字/秒、显存峰值 0.83 GB、与整段前向 argmax 一致 256/256（值表放显存 37.5 字/秒）。主判据（DA20 完赛后才有）：DS20 对 DA20 的终点 ppl@384 改善 ≥ 2.0% 且三长度均值 ≥ 1.5%；与 DS10 的 −4.87% 相比判持平 / 继续放大 / 回落（±1.5 个百分点）；只杀守门：第 50,000 步 ppl@384 > DA10 同步数值 × 1.05 即终止。预期：DS20 比 DS10 低 5%–8%，DS20 对 DA20 −4% ~ −6.5%，DA20 对 DA10 −4.5% ~ −7.5% | `ufw_ds20.chain_args.sh`, `ufw_da20.chain_args.sh`, `verdict_ds20.py`, `train_ufw.py`, `v35_release/results/ufw_ds20/`, `v35_release/results/ufw_da20/` |
| **公开参照模型阶梯（同一批留出文档，2026-12-24）** | DS10 vs 10 个公开基座模型 | `[R15]` | 用 `eval_bpb_ref.py` 把 10 个公开模型放到与 MiniCPM 基线完全相同的 512 篇留出文档上量 BPB（各模型用自己的分词器，按字节归一；CPU fp32，MiniCPM 的 CPU 校准 1.0300 对 GPU 1.0304），用来按「超过某个模型」的新目标选定对手 | — | 见本次提交 (2026-12-24) | **DS10（1.2022）已超过 Llama-3.2-1B（1.2530，12.4 亿参数）与 Qwen3-0.6B 对话版（1.2055）**；再往上依次是 Gemma-3-1B-pt `1.1482`（还差 4.5%，选定为下一个目标）、Qwen2.5-0.5B 基座 `1.0790`、Qwen3-0.6B-Base `1.0472`、MiniCPM5-1B-Base `1.0300`、Qwen2.5-1.5B `0.9521`；SmolLM2-135M / 360M 远在我们之下 | `eval_bpb_ref.py`, `v35_release/results/bpb_refs/LADDER.md` |
| **UFW-LR / UFW-DS40 / UFW-DA40（预注册，2026-12-24）** | UFW-DS20 / UFW-DA20 | `[R1,R2,R5,R12,R13,R14,R15]` | 学习率筛选（5 层稠密，104,088 步 = 1.28B token，峰值 3e-4 / 6e-4 / 1e-3；3e-4 从未在这套数据上调过）+ 从 DS20 / DA20 的终点接着训：21 个没见过的分片（019、021–040，11.97B token，971,858 步），两条谱系累计 22.23B token；新代码 `--init_resume_from`（步号连续，学习率计划与数据顺序重启）、表后端与梯度累积的接线 | 同 DS20 / DA20 | 预注册 `0844291` → 事故记录与学习率判读见本次提交 (2026-12-27) | **UFW-LR 判读：继续用 3e-4**（2026-12-27 04:42）：1.28B token 上 6e-4 的 ppl@384 比 3e-4 低 −1.92%、1e-3 低 −1.89%，都没过预注册的 2% 线；BPB 1.3568 / 1.3479 / 1.3463；预判（6e-4 低 1%–3%、1e-3 不确定）命中；DS40 / DA40 保持 3e-4。**DA20 完成**（12-29 16:04，配对判据通过，见上一行）；**DS40 → DA40 队列 12-29 16:08 起跑**（DS40 约 81 小时、DA40 约 68 小时；显卡为锁定原状、功耗墙 425 W）。**DS40 完成**（2027-01-02 14:24）：ppl 14.415 / 12.966 / 12.863，BPB **1.1347**，目标 ≤ 1.1482 命中（低 1.18%；预注册估 1.142）；对 DS20 ppl@384 −6.54%、BPB −2.68%；墙钟 94.04 小时，含两次 `0x12B` 宿主蓝屏停机 12.59 小时，从自己的续训档恢复两次（续训档未保存 `sched_origin` 的缺陷随之修复，`abb3200`）；终点权重完整性扫描无异常。DA40 于 01-02 14:28 起跑，配对判读待定。顺序：DS20 → 学习率筛选 → DA20 → DS40 → DA40。**数据完整性事故（2026-12-27 00:31）**：分片 001 的 token 文件发生静默损坏——571,201,521 个 token 里 4 个各翻转同 1 个比特位，文件大小与修改时间都不变；第三臂启动时被哈希校验门拦下（失败即拒），没有运行在坏数据上训练。用原始 parquet 重新分词得到的文件与登记哈希逐位一致，替换后 40 片全量重校验通过，队列 00:49 重启。`ufw_lr3e4` 早于损坏完赛，不受影响；`ufw_lr6e4` 的结果保留（影响上限：12.8 亿训练 token 里的 4 个）。证据 `F:\OpenASH_loom_archive\_corrupt_20261227\`，比对输出 `v35_release/results/data_incident_20261227/`判据：学习率——更高的值比 3e-4 低 ≥ 2.0% 才采用；DS40 对 DA40 的终点 ppl@384 改善 ≥ 2.0%（均值 ≥ 1.5%），并与 DS20 的增益比趋势；目标：DS40 的 BPB ≤ 1.1482（在同一批留出文档上越过 Gemma-3-1B-pt），同时如实报告 DA40 是否也在线下。预期（如实）：DS40 约 1.142，贴线，余量约 0.5%；DA40 约 1.162 | `ufw_lr3e4.chain_args.sh`, `ufw_lr6e4.chain_args.sh`, `ufw_lr1e3.chain_args.sh`, `ufw_ds40.chain_args.sh`, `ufw_da40.chain_args.sh`, `verdict_lr.py`, `verdict_ds40.py` |
| **工程验证：表搬出显存、梯度累积、接着训（2026-12-26）** | DS20 之后的空档 | `[R1,R2,R12]` | 表后端 `--pkm_table gpu|host_moments|host|file`（值表与 Adam 矩可放到主机内存；快照式后端用「活表 + 两个轮换快照槽」保证续训档与表严格同步）、梯度累积 `--accum`、接着训 `--init_resume_from`（步号连续、学习率计划与数据顺序重启）；默认路径不变 | — | 见本次提交 (2026-12-26) | **通过**：CPU 单元测试 58 项；GPU 上 `host_moments` 对现有实现的差等于现有实现自己跑两遍的差（8.3e-05）；每记忆层每步的表开销 `gpu` 11–24 ms、`host_moments` 44–62 ms、`file` 98–128 ms；梯度累积 ppl@384 差 +0.02%、显存 8.11 → 5.21 GB；接着训的学习率与数据顺序正确重启；三种后端训练 120 步 ppl@384 相差 ≤ 0.01%；默认路径回归 DA10 BPB 1.2233。验证抓到 6 个 bug（含一个把默认评测路径弄坏的函数内 `import json`），全部上线前修掉。硬盘冷随机 4 KB 读实测仅 644–15,696 IOPS → 超出内存的表无法按可接受速度训练，活表必须在内存里 | `spm_host.py`, `test_spm_host.py`, `test_spm_host_gpu.py`, `bench_nvme_4k.py`, `train_ufw.py`, `spm.py`, `eval_bpb.py`, `v35_release/results/spm_host/` |
| **GPU 固件级解锁 A/B（2026-12-27）** | DS20 → DA40 之间的硬件条件变更 | `[R1,R2,R12,R17]` | 社区工具 nv-uefi-unlocker v2.2.1（UEFI 预驱动阶段解除张量核心 FP32 累加路径的半速限制；不刷 VBIOS，断电即复原）。用冻结的 DS40 参数从 DS20 的终点续训档真实训 1000 步做 A/B：锁定臂 × 3、解锁臂 × 2 / 档（425 W；530 W 仅在用户同意时）。等价性 = 终点续训档逐张量最大差与终点 val384 的跨组差 ≤ 2 × 组内差 + 下限；速度 = 稳态步时之比；读回以 U 盘 `loader.log` 为准（`ssdiag` 完整模式在本机不用：VBS 运行时它拒绝加载驱动） | — | 预注册见本次提交 (2026-12-27) | **不采用**（2026-12-27 判读）：解锁事务在 4090 D（2685）上完整成功——门开、选择器 `0x88888888 / 0x8`、复位后与交棒前读回完好（该型号首份实机全链记录）；训练结果等价（权重跨组最大差 2.756e+00 ≤ 2 × 组内 2.641e+00，val384 跨组 4.4e-3 ≤ 2 × 组内 3.6e-3）；探针 tf32 70.4 → 120.0、fp16 135.0 → 157.8、bf16 方阵 134.6 → 136.7 TFLOPS；但真实训练步只快 +4.3%（425 W）/ +5.3%（530 W），不到 10% 的采用线。逐内核实测查明原因：每步 29% 是 cuBLAS 矩阵乘、35% 是 Triton 线性注意力等内核、30% 是碎片小算子；矩阵乘里占六成的 64×64 小分块内核只快 1%–4%，128×64 / 128×256 分块的快 16%–31%，Triton 的 `chunk_gated_delta_rule_fwd_kernel_h` 快 21%；同一个 8192 方阵换路径差别很大（默认 cuBLAS 130.8 → 131.5，TN 排布 140.8 → 173.3，`torch.compile` 自动调优的 Triton 内核 84.2 → 208.6 TFLOPS）；文献里 bf16 +63% 的那篇用的是 cuBLAS 12.0，CUDA 13.x 的配对证据只有 +16%。预判（等价 PASS、425 W ≤ 1.05、530 W 1.05–1.17）三项命中。偏离：对照运行为从零初始化（`--fresh` 使接着训失效）、第二次开机用 15 秒武装模式、回到原状需关机而非重启（已关机复位）；DA20 暂停于 10:48（第 80,000 步续训档完好），14:18 在锁定状态下续跑。后续候选（未做）：按形状让 Triton 模板参与 GEMM 选型 | `v35_release/results/gpu_unlock/`, `ufw_ds40.chain_args.sh` |

### 4.7 独立上游开源算子贡献（FLA PR #1706）

| 算子 / PR | 来源与依赖 | 外部依赖 | 核心内容 | 上游提交链（`ops/decay-max-scan`） | 本仓归档 SHA | 当前状态 |
|---|---|---|---|---|---|---|
| **`decay_max_scan` (FLA PR #1706)** | OpenASH ① 通道衰减最大值扫描独立抽象；关联 FLA Issue #1705 | `[R1,R11,R12]` | 输入依赖衰减运行最大值扫描 `e_t = max(x_t, g_t · e_{t-1})` 三趟分块 Triton 前反向核 + 单步 `fused_recurrent` + 变长 `cu_seqlens` + 标度抗溢出测试 | `bc187bf0` → `e39a757`（修 6 项初审）→ `9e1d72f`（修回退变长越界）→ **`13ff1e0`**（修 fp32 范数溢出） | `6854522`, `a0623b0` | **H100 CI 22/22 `success`**（2026-12-12 23:54 机器人确认无阻塞项），等上游维护者人工签字合并 |

---

## 五、逐版本可直接复制的 BibTeX 模板

> 下方每一条都带精确的 `version` 与 `url`（直接指向对应判读或实现 commit）。若在论文中引用某一特定版本，直接复制对应条目即可；若该版本基于 GDN / FLA，建议在正文中并列引用 `[R1]` 与 `[R2]`。

### 5.1 引用 OpenASH v1（85M 初代 Cummax 无 Softmax 模型）
```bibtex
@misc{dfytensor2026openash_v1,
  author       = {dfytensor},
  title        = {OpenASH-85M (v1): A Softmax-Free Language Model with Cumulative-Max Attention and Stateful O(1) Inference},
  year         = {2026},
  version      = {v1-85m (commit ee5dc0f)},
  howpublished = {GitHub repository},
  url          = {https://github.com/dfytensor/OpenAshAnyWhere/tree/ee5dc0f}
}
```

### 5.2 引用 `v53dmk`（DMDA 双记忆 + MEM 永久头移位写入，首个在召回上胜过 GDN 的三通道模型）
```bibtex
@misc{dfytensor2026openash_dmk,
  author       = {dfytensor},
  title        = {OpenASH v53dmk: Dual-Memory Delta Architecture with Shifted-Write Permanent Transition Heads},
  year         = {2026},
  version      = {v53dmk (impl f4d5e07; verdict 52e938c; FAIR-1 note 906c212)},
  howpublished = {GitHub repository},
  url          = {https://github.com/dfytensor/OpenAshAnyWhere/tree/52e938c},
  note         = {Built on FLA chunk\_gated\_delta\_rule (Yang \& Zhang, 2024). Equal-scale 105.2M; recall +0.312 (5/5 gaps) over fair-recipe GDN.}
}
```

### 5.3 引用 `v53dy`（LEAN-2 精简五层主干，等规模速度持平 GDN 的 OpenASH 底座）
```bibtex
@misc{dfytensor2026openash_dy,
  author       = {dfytensor},
  title        = {OpenASH v53dy (LEAN-2): Five-Layer Lean Dual-Memory Backbone with Full-Rank Embeddings and Speed Parity to GDN},
  year         = {2026},
  version      = {v53dy (verdict 7e337c4; TF5 speedup b8163f0; seed-2 2d3d0da)},
  howpublished = {GitHub repository},
  url          = {https://github.com/dfytensor/OpenAshAnyWhere/tree/2d3d0da},
  note         = {105.5M params; 2-seed mean recall +0.242 (10/10 gaps) over fair-recipe GDN; 123.5 ms/step vs GDN 122.0 ms/step.}
}
```

### 5.4 引用 `v53dye` 与 `v53dye2`（精确槽位转移表 EST v1 / 带精确标签校验的双头 2g+3g EST v2）
```bibtex
@misc{dfytensor2026openash_dye2,
  author       = {dfytensor},
  title        = {OpenASH v53dye2 (EST v2): Tagged Dual-Head (2-gram + 3-gram) Exact Slot Transition Table for Long-Range Associative Recall},
  year         = {2026},
  version      = {v53dye2 (impl 14e0263; verdict 7f1ed71; precedes v53dye e553194)},
  howpublished = {GitHub repository},
  url          = {https://github.com/dfytensor/OpenAshAnyWhere/tree/7f1ed71},
  note         = {106.23M params (99.94\% of GDN); 384 KB shared EST state; recall +0.935 mean gain (5/5 gaps; gap-384 +1.430) over fair-recipe GDN.}
}
```

### 5.5 引用 `GM-5`（`gdnm5`：GDN 主干 + 带标签双头 EST，首次在 LM、长度、召回三项全面胜过/持平公平配方 GDN）
```bibtex
@misc{dfytensor2026openash_gm5,
  author       = {dfytensor},
  title        = {OpenASH GM-5 (gdnm5): Gated DeltaNet with Tagged Dual-Head Exact Slot Transition Tables},
  year         = {2026},
  version      = {GM-5 / gdnm5 (impl 530ec0b; verdict e324e0c)},
  howpublished = {GitHub repository},
  url          = {https://github.com/dfytensor/OpenAshAnyWhere/tree/e324e0c},
  note         = {Builds on FLA GatedDeltaNet (Yang et al., 2025). 106.29M params (100.00\% of GDN); LM -0.97\%, length +0.69\%, recall +0.444 (5/5 gaps) over fair-recipe GDN.}
}
```

### 5.6 引用 `GM-6`（`gdnm6`：纯 GDN 主干 + 输出端上下文连击直通词表指针 `EST-PTR`）
```bibtex
@misc{dfytensor2026openash_gm6,
  author       = {dfytensor},
  title        = {OpenASH GM-6 (gdnm6): Gated DeltaNet with Output-Stage Context- and Streak-Gated Exact Slot Pointer Copy (EST-PTR)},
  year         = {2026},
  version      = {GM-6 / gdnm6 (impl 1e464af; verdict 2f09576)},
  howpublished = {GitHub repository},
  url          = {https://github.com/dfytensor/OpenAshAnyWhere/tree/2f09576},
  note         = {Builds on FLA GatedDeltaNet (Yang et al., 2025). 105.95M params (99.68\% of GDN); 24,898-param pointer gate; 384 KB state; 2-seed mean (seeds 2024/2025): LM -2.29\%, length -1.59\%, L=2048 ppl 6.00 (seed-2 5.99, 10/10 far buckets), recall +0.969 (10/10 gaps, seed diff 0.016, gap-384 +1.515) over fair-recipe GDN; 134-135 ms/step; 10/10 bitwise causality audit passed.}
}
```

### 5.6b 引用 `v53dye3`（OpenASH `dy` + 输出端 `EST-PTR`，全仓库最高召回纪录 `+1.246` 对 GDN）
```bibtex
@misc{dfytensor2026openash_dye3,
  author       = {dfytensor},
  title        = {OpenASH v53dye3: Lean Dual-Memory Backbone with Output-Stage Exact Slot Pointer Copy (EST-PTR)},
  year         = {2026},
  version      = {v53dye3 (impl fa9c291; verdict fa800bb)},
  howpublished = {GitHub repository},
  url          = {https://github.com/dfytensor/OpenAshAnyWhere/tree/fa800bb},
  note         = {105.52M params (99.27\% of GDN); 384 KB state; recall +1.246 mean gain (5/5 gaps; gap-384 +1.899) over fair-recipe GDN; length -0.45\%; 141 ms/step; 10/10 bitwise causality audit passed.}
}
```

### 5.7 引用上游 FLA 算子 PR #1706（`decay_max_scan`）
```bibtex
@misc{dfytensor2026fla_decay_max_scan,
  author       = {dfytensor},
  title        = {decay\_max\_scan: Input-Dependent Decay Running-Max Scan Operator for Flash Linear Attention (PR \#1706)},
  year         = {2026},
  version      = {PR \#1706 (commit 13ff1e0; design discussion \#1705)},
  howpublished = {GitHub Pull Request, fla-org/flash-linear-attention},
  url          = {https://github.com/fla-org/flash-linear-attention/pull/1706},
  note         = {Three-pass chunked Triton forward/backward and fused\_recurrent single-step operator; H100 CI 22/22 passed.}
}
```

---

## 六、他人如何逐版本查证与复现（Verification & Reproducibility）

1. **按 Commit 精确检出任意版本**：
   ```bash
   git clone https://github.com/dfytensor/OpenAshAnyWhere.git
   cd OpenAshAnyWhere
   git checkout <commit_sha>   # 例如 7f1ed71 (dye2), e324e0c (GM-5), 1e464af (GM-6)
   ```
2. **用统一构造入口复现任意变体**：
   ```bash
   # 查看并构造任意已登记架构（train_ab.py build(arch)）
   python -c "from train_ab import build; m = build('v53dye2'); print(sum(p.numel() for p in m.parameters()))"
   # 完整配对训练（以 v53dye2 / gdnm5 / gdnm6 为例）
   bash chain_dye2.sh   # 或 bash chain_gm5.sh / bash chain_gm6.sh
   ```
3. **核对独立归档证据（不重训即可审计）**：
   - 预注册与完整实验判读：[`REPORT_v35.md`](REPORT_v35.md)（所有预注册时间早于训练结果，均有 Git 时间戳可查）。
   - 机械执行判读日志：`verdict_*.out`（由 `verdict_dyvar.py` / `verdict_fair.py` / `verdict_gm5_extra.py` / `verdict_gm6_extra.py` 生成）。
   - 官方四探针与 L=2048 原始 JSON：`v35_release/results/longrange_results_*.json` 与 `v35_release/results/pos2048_*.json`。
   - 机制消融诊断日志：`diag_dy_recall.out`、`diag_dy_oracle.out`、`diag_est.out`、`diag_est2.out`、`diag_gm5.out`、`diag_gm6.out`。
   - 历史初始化哈希基线与回归门：`init_baseline.json`（79 个已登记架构，每次合入新变体前均验证所有既有架构 0 变化）。
4. **科学记录承诺**：本仓库所有负结果、中性结果、实现失误、硬件静默损坏事件及历史口径撤回均保留原始提交与更正注记，不删改历史提交。
