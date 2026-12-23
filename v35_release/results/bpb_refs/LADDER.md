# 公开参照模型阶梯：同一批 512 篇留出文档（1,289,976 字节）上的 BPB

每个模型用自己的分词器编码同一批原文，BPB = 总 NLL / (总字节 × ln 2)，与分词器无关；口径与 `eval_bpb.py` 里的 MiniCPM 评测一致。
评测脚本 `eval_bpb_ref.py`。除 MiniCPM 的 GPU 读数（1.0304，来自此前每条链的 BPB 步骤）外均为 CPU fp32 评测。

| 模型 | 参数（名义） | BPB | 每 token 字节 | 结构 | 评测 |
|---|---:|---:|---:|---|---|
| Qwen2.5-1.5B | 1.54B | **0.9521** | 3.92 | qwen2，28 层，宽 1536，词表 151665 | CPU fp32 |
| MiniCPM5-1B-Base | 1.08B | **1.0300** | 4.21 | llama，24 层，宽 1536，词表 130560 | CPU fp32 |
| Qwen3-0.6B-Base | 596M | **1.0472** | 3.92 | qwen3，28 层，宽 1024，词表 151669 | CPU fp32 |
| Qwen2.5-0.5B | 494M | **1.0790** | 3.92 | qwen2，24 层，宽 896，词表 151665 | CPU fp32 |
| Qwen2.5-0.5B-Instruct | 494M | **1.0992** | 3.92 | qwen2，24 层，宽 896，词表 151665 | CPU fp32 |
| gemma-3-1b-pt | 1.00B | **1.1482** | 3.66 | gemma3_text，26 层，宽 1152，词表 262145 | CPU fp32 |
| Qwen3-0.6B | 596M | **1.2055** | 3.92 | qwen3，28 层，宽 1024，词表 151669 | CPU fp32 |
| Llama-3.2-1B | 1.24B | **1.2530** | 3.20 | llama，16 层，宽 2048，词表 128256 | CPU fp32 |
| SmolLM2-360M | 361M | **1.6387** | 1.58 | llama，32 层，宽 960，词表 49152 | CPU fp32 |
| SmolLM2-135M | 135M | **1.7454** | 1.58 | llama，30 层，宽 576，词表 49152 | CPU fp32 |

## 我们的位置

| | 激活参数 | 盘上参数 | 训练 token | BPB |
|---|---:|---:|---:|---:|
| DS10（当前最好） | 176,280,770 | 5.37 亿 | 51.3 亿 | **1.2022** |
| DA10（同骨干稠密参照） | 176,538,810 | 0 | 51.3 亿 | 1.2233 |
| A10 | 176,538,810 | 0 | 25.6 亿 | 1.2581 |

对每一个模型，DS10 的 BPB 还要再变动多少才能与它持平（负数 = 还要再降这么多；正数 = 已经领先这么多）：

| 模型 | 参数 / 我们的激活参数 | 它的 BPB | DS10 相对它还需变动 |
|---|---:|---:|---:|
| Qwen2.5-1.5B | 8.7 倍 | 0.9521 | -20.81% |
| MiniCPM5-1B-Base | 6.1 倍 | 1.0300 | -14.32% |
| Qwen3-0.6B-Base | 3.4 倍 | 1.0472 | -12.89% |
| Qwen2.5-0.5B | 2.8 倍 | 1.0790 | -10.25% |
| Qwen2.5-0.5B-Instruct | 2.8 倍 | 1.0992 | -8.57% |
| gemma-3-1b-pt | 5.7 倍 | 1.1482 | -4.49% |
| Qwen3-0.6B | 3.4 倍 | 1.2055 | +0.27% |
| Llama-3.2-1B | 7.0 倍 | 1.2530 | +4.23% |
| SmolLM2-360M | 2.0 倍 | 1.6387 | +36.31% |
| SmolLM2-135M | 0.8 倍 | 1.7454 | +45.19% |

## 校准

MiniCPM5-1B-Base 在 CPU（fp32）上是 **1.0300**，此前每条链在 GPU（bf16）上给出的是 1.0304，相差 0.03%：CPU 这套评测与 GPU 口径一致。

## 读这张表要注意的

- 这是中文网页留出集上的下一 token 预测（BPB），不是知识、对话或指令能力。对话版（Instruct）在原始文本上天然略吃亏，对外比较一律用同尺寸的基座版。
- 各模型的分词器不同，BPB 已按字节归一；「每 token 字节」一列只说明分词效率，不进入比较。
- 评测是确定性的（同一模型重复评测结果相同），所以 0.3% 以内的差距也是真实差距，但它只说明这份 512 篇的留出集。
- 我们的 DS10 用了 51.3 亿 token；这些公开模型的训练数据是万亿到几十万亿 token 量级。

## 来源

- **Llama-3.2-1B**：source: ModelScope LLM-Research/Llama-3.2-1B (revision master) https://modelscope.cn/models/LLM-Research/Llama-3.2-1B；fetched: 2026-12-23 22:53:28；0b4284c1f87029e67654c7953afa16279961632cf73dcfe33374c4c2f298fa35  LICENSE.txt；bfb5d39c327ee5c3a65e3574596ff30b052a445cfc59a25bdf3b4c0c5a44f4d2  config.json；44136fa355b3678a1146ad16f7e8649e94fb4fc21fe77e8310c060f61caaff8a  configuration.json；da81b0dd4001a8e19fb5840d2b524f6957f44ddde6f5c3fe32b1f36cef5205bf  generation_config.json；cc2e013b7545f183ef03e079a3c91c6f364fa37e4068c512d7dd843e59024535  special_tokens_map.json；79e3e522635f3171300913bb421464a87de6222182a0570b9b2ccba2a964b2b4  tokenizer.json；8004530facf809ac432114de2a4dcc65fcb632da5ec16d666091aeb6a2ee444a  tokenizer_config.json；68a2e4be76fa709455a60272fba8e512c02d81c46e6c671cc9449e374fd6809a  model.safetensors。model.safetensors 的 SHA-256 前 16 位 68a2e4be76fa7094
- **MiniCPM5-1B-Base**：本机已有。model-00000-of-00001.safetensors 的 SHA-256 前 16 位 bcf629379a6f5f5e
- **Qwen2.5-0.5B-Instruct**：本机已有。model.safetensors 的 SHA-256 前 16 位 fdf756fa7fcbe740
- **Qwen2.5-0.5B**：本机已有。model.safetensors 的 SHA-256 前 16 位 88c142557820ccad
- **Qwen2.5-1.5B**：source: ModelScope Qwen/Qwen2.5-1.5B (revision master) https://modelscope.cn/models/Qwen/Qwen2.5-1.5B；fetched: 2026-12-23 22:43:44；0e8c8aa86468aba09c9d32157ff4bc2301c7e6c50e4398960425b2ea71e66f77  config.json；44136fa355b3678a1146ad16f7e8649e94fb4fc21fe77e8310c060f61caaff8a  configuration.json；8c970692323e3ea0e9b8b0a4dca79388d31226e41f83c9fd6014804280ebf6e8  generation_config.json；599bab54075088774b1733fde865d5bd747cbcc7a547c5bc12610e874e26f5e3  merges.txt；c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539  tokenizer.json；c91efca15ceff6e9ee9424db58a6f59cd41294e550a86cbd07e3c1fb500b34f9  tokenizer_config.json；ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910  vocab.json；a961db72e75d52b18e6b0c9d379e51a26973b233385e0e127fdda7d648aec796  model.safetensors。model.safetensors 的 SHA-256 前 16 位 a961db72e75d52b1
- **Qwen3-0.6B-Base**：source: ModelScope Qwen/Qwen3-0.6B-Base (revision master) https://modelscope.cn/models/Qwen/Qwen3-0.6B-Base；fetched: 2026-12-23 22:38:58；504a6b58c4271583724e66584b6b7698aea18450209df6b2f7582df0e89cee59  config.json；f888421726665e8a84b738eed42a64875aed79de8be7daade851ac8bf4c0cef9  configuration.json；8c970692323e3ea0e9b8b0a4dca79388d31226e41f83c9fd6014804280ebf6e8  generation_config.json；8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5  merges.txt；c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539  tokenizer.json；3c04ed3ca964ea2f6b2b5faf0dc4d31aec1cb1e8b4bcf63f402d295046b422b5  tokenizer_config.json；ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910  vocab.json；cd2a512003e2f9f3cd3c32a9c3573f820bb28c940f73c57b1ddaa983d9223eba  model.safetensors。model.safetensors 的 SHA-256 前 16 位 cd2a512003e2f9f3
- **Qwen3-0.6B**：source: ModelScope Qwen/Qwen3-0.6B (revision master) https://modelscope.cn/models/Qwen/Qwen3-0.6B；fetched: 2026-12-23 23:04:18；660db3b73d788119c04535e48cf9be5f55bc3100841a718637ae695b442f27dd  config.json；f888421726665e8a84b738eed42a64875aed79de8be7daade851ac8bf4c0cef9  configuration.json；2325da0f15bb848e018c5ae071b7943332e9f871d6b60e2ed22ca97d4cb993d2  generation_config.json；8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5  merges.txt；aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4  tokenizer.json；d5d09f07b48c3086c508b30d1c9114bd1189145b74e982a265350c923acd8101  tokenizer_config.json；ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910  vocab.json；f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b  model.safetensors。model.safetensors 的 SHA-256 前 16 位 f47f71177f32bcd1
- **SmolLM2-135M**：source: ModelScope HuggingFaceTB/SmolLM2-135M (revision master) https://modelscope.cn/models/HuggingFaceTB/SmolLM2-135M；fetched: 2026-12-23 23:07:58；1d556eab73b69c7f11f64c557a2f9c6f440bd4c6b89bb2584a6b498c92603843  config.json；f888421726665e8a84b738eed42a64875aed79de8be7daade851ac8bf4c0cef9  configuration.json；2056c988e990b0d13670f63f2f3b87b3b6d07edaf7a3416998ba27dab2d8a059  generation_config.json；0b54e8aa4e53d5383e2e4bc635a56b43f9647f7b13832d5d9ecd8f82dac4f510  merges.txt；e786b595b9a23148bf1630df78d9037a048ea671e48bfd3549a1e3c233742bb3  special_tokens_map.json；9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c  tokenizer.json；4bb9af56a342753d39374f4016a16574cab299fe088e896f425ce3c433f61424  tokenizer_config.json；82b84012e3add4d01d12ba14442026e49b8cbbaead1f79ecf3d919784f82dc79  vocab.json；80521b40281d6ce74e35c9282c22539e75aa0ac8578892b2a59955ef78d55da1  model.safetensors。model.safetensors 的 SHA-256 前 16 位 80521b40281d6ce7
- **SmolLM2-360M**：source: ModelScope HuggingFaceTB/SmolLM2-360M (revision master) https://modelscope.cn/models/HuggingFaceTB/SmolLM2-360M；fetched: 2026-12-23 22:41:53；34f7801487078de7e434e19162c497e5cc6ff397080e40e8586627cb68a5168a  config.json；f888421726665e8a84b738eed42a64875aed79de8be7daade851ac8bf4c0cef9  configuration.json；2056c988e990b0d13670f63f2f3b87b3b6d07edaf7a3416998ba27dab2d8a059  generation_config.json；0b54e8aa4e53d5383e2e4bc635a56b43f9647f7b13832d5d9ecd8f82dac4f510  merges.txt；e786b595b9a23148bf1630df78d9037a048ea671e48bfd3549a1e3c233742bb3  special_tokens_map.json；9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c  tokenizer.json；4bb9af56a342753d39374f4016a16574cab299fe088e896f425ce3c433f61424  tokenizer_config.json；82b84012e3add4d01d12ba14442026e49b8cbbaead1f79ecf3d919784f82dc79  vocab.json；7aaff6661428bed033abba9522bec81938678642cca3181fe752b6ca9e1e540f  model.safetensors。model.safetensors 的 SHA-256 前 16 位 7aaff6661428bed0
- **gemma-3-1b-pt**：source: ModelScope LLM-Research/gemma-3-1b-pt (revision master) https://modelscope.cn/models/LLM-Research/gemma-3-1b-pt；fetched: 2026-12-23 22:59:22；50b2f405ba56a26d4913fd772089992252d7f942123cc0a034d96424221ba946  added_tokens.json；4dd5218cebc4fdea9004b944d34672a2d47f9ef930e3bb16a3fc4bbbe0fcee81  config.json；f888421726665e8a84b738eed42a64875aed79de8be7daade851ac8bf4c0cef9  configuration.json；fd9324becc53c4be610db39e13a613006f09fd6ef71a95fb6320dc33157490a3  generation_config.json；2f7b0adf4fb469770bb1490e3e35df87b1dc578246c5e7e6fc76ecf33213a397  special_tokens_map.json；7d4046bf0505a327dd5a0abbb427ecd4fc82f99c2ceaa170bc61ecde12809b0c  tokenizer.json；1299c11d7cf632ef3b4e11937501358ada021bbdf7c47638d13c0ee982f2e79c  tokenizer.model；4d97b6d876fd05ffaf72c3243231975c50263ad4fc620bc9f0b44be2ca11fa31  tokenizer_config.json；ee5250f6eb1aa7cfb729dfd4dc8d9964fd772324776c6d00bf2bc674c069cb27  model.safetensors。model.safetensors 的 SHA-256 前 16 位 ee5250f6eb1aa7cf
