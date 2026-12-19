# MiniMind 官方分词器实测

文件：`F:\OpenASH2605\openashvoc2\data\ext\minimind\hf_v2_tokenizer.json`

model.type = BPE；词表 6400；merges 6141 条；pre_tokenizer = {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true}；decoder = {"type": "ByteLevel", "add_prefix_space": true, "trim_offsets": true, "use_regex": true}；added_tokens = 3
词表构成：单字符 256｜ASCII 含字母 1162（其中多字母英文词 1100）｜ByteLevel 记号（Ġ/Ċ）2164
id 0–40：'<|endoftext|>' | '<|im_start|>' | '<|im_end|>' | '!' | '"' | '#' | '$' | '%' | '&' | "'" | '(' | ')' | '*' | '+' | ',' | '-' | '.' | '/' | '0' | '1' | '2' | '3' | '4' | '5' | '6' | '7' | '8' | '9' | ':' | ';' | '<' | '=' | '>' | '?' | '@' | 'A' | 'B' | 'C' | 'D' | 'E'
id 1000–1020：'æł¼' | 'Ġar' | 'æľ¯' | 'éĿŀ' | 'Ġdo' | 'Ġmay' | 'æĭ©' | 'ue' | 'éĢīæĭ©' | 'ry' | 'éĥ' | 'Ġlike' | 'ong' | 'èģ' | '``' | 'ile' | 'æ±Ĥ' | 'Ġnew' | 'ient' | 'Ġimpact'
id 3000–3020：'åĥı' | 'åıĳçĶŁ' | 'fact' | 'åı¯ä»¥åľ¨' | 'ç«Ļ' | 'æĭī' | 'æµİ' | 'Ġchatbots' | 'Ġbreak' | 'è¡¡' | 'çŁ³' | 'æĮģç»Ń' | 'life' | 'Ġ10' | 'æ´Ĺ' | 'ĠAdditionally' | 'å£«' | 'ember' | 'Ġgoals' | 'å¾®'
末尾 30：'éĽħ' | 'çļĦçŁ¥' | 'Ġentire' | 'è®²è¿°' | 'äºĨä¸ĢäºĽ' | 'åįıä½ľ' | 'ĠBus' | 'å°¾' | 'çļĦæķĻ' | 'olog' | 'Ġsigns' | 'Ġspeaker' | 'çļĦéŁ³ä¹Ĳ' | 'Ġnovel' | 'å±ħæ°ĳ' | 'çļĦåıĺåĮĸ' | 'å°½éĩı' | 'Ġspirit' | 'å®Įç¾İ' | 'è´·' | 'å¿ħè¦ģçļĦ' | 'ief' | 'ç¤ºä¾ĭ' | 'Ġdiv' | 'æķ´æķ°' | 'Ġeconomy' | 'Ġethically' | 'éĻĪ' | 'Ġschools' | 'Ġnetworks'

tokenizer_config：`{"tokenizer_class": "PreTrainedTokenizerFast", "model_max_length": 32768, "unk_token": "<|endoftext|>", "pad_token": "<|endoftext|>", "eos_token": "<|im_end|>", "bos_token": "<|im_start|>"}`

unk id： None

## 切分样例

`The quick brown fox jumps over the lazy dog. Counterintuitively, this works.`

→ 28 token：'The' | 'Ġquick' | 'Ġb' | 'row' | 'n' | 'Ġf' | 'ox' | 'Ġj' | 'um' | 'ps' | 'Ġover' | 'Ġthe' | 'Ġl' | 'az' | 'y' | 'Ġdog' | '.' | 'ĠC' | 'ou' | 'nter' | 'int' | 'u' | 'itive' | 'ly' | ',' | 'Ġthis' | 'Ġworks' | '.'

`RWKV模型的推理显存占用比同规模Transformer低很多`

→ 21 token：'R' | 'W' | 'K' | 'V' | 'æ¨¡åŀĭ' | 'çļĦæİ¨' | 'çĲĨ' | 'æĺ¾' | 'åŃĺ' | 'åįł' | 'çĶ¨' | 'æ¯Ķ' | 'åĲĮ' | 'è§Ħ' | 'æ¨¡' | 'T' | 'rans' | 'form' | 'er' | 'ä½İ' | 'å¾Īå¤ļ'

`def binary_search(arr, x): return self.hidden_size`

→ 21 token：'def' | 'Ġb' | 'in' | 'ary' | '_' | 'se' | 'arch' | '(' | 'arr' | ',' | 'Ġx' | '):' | 'Ġreturn' | 'Ġself' | '.' | 'h' | 'id' | 'den' | '_' | 's' | 'ize'

`人工智能是计算机科学的一个分支。`

→ 8 token：'äººå·¥æĻºèĥ½' | 'æĺ¯' | 'è®¡ç®Ĺæľº' | 'ç§ĳåŃ¦' | 'çļĦä¸Ģä¸ª' | 'åĪĨ' | 'æĶ¯' | 'ãĢĤ'

`2024-01-01 node.js self-attention`

→ 18 token：'20' | '24' | '-' | '0' | '1' | '-' | '0' | '1' | 'Ġn' | 'ode' | '.' | 'j' | 's' | 'Ġself' | '-' | 'at' | 't' | 'ention'

`Привет мир`

→ 19 token：'Ð' | 'Ł' | 'Ñ' | 'Ģ' | 'Ð' | '¸' | 'Ð' | '²' | 'Ð' | 'µ' | 'Ñ' | 'Ĥ' | 'Ġ' | 'Ð' | '¼' | 'Ð' | '¸' | 'Ñ' | 'Ģ'

## 单独使用的压缩率（与 OpenASHVoc2 同一批留出集）

| 留出集 | 字符 | token | bytes/token | chars/token | 无损 |
|---|---|---|---|---|---|
| zh_ufw | 3798175 | 3387861 | 2.883 | 1.121 | 300/300 |
| en_ufw | 5613583 | 1721694 | 3.274 | 3.260 | 300/300 |
| zh_wiki | 1795618 | 1939454 | 2.294 | 0.926 | 300/300 |
| code_stack | 15297494 | 8027865 | 1.916 | 1.906 | 300/300 |
| code_repo | 1739468 | 791712 | 2.294 | 2.197 | 213/300 |
| zh_mm | 1446263 | 1075104 | 3.764 | 1.345 | 300/300 |
| mm_tail | 1535993 | 1019468 | 3.349 | 1.507 | 300/300 |
| en_mm | 2193157 | 856191 | 2.589 | 2.562 | 300/300 |
| zh_sft | 737714 | 411080 | 3.177 | 1.795 | 300/300 |
| en_gut | 1122248 | 404870 | 2.820 | 2.772 | 281/300 |
| xlang | 1695988 | 829828 | 2.088 | 2.044 | 300/300 |
| **全部** | 36975701 | 20465127 | **2.488** | **1.807** | |

中文混合：**2.934 bytes/token，1.189 字/token**

## 接到 OpenASHVoc2 `u16_bi0` 后面当兜底（估算）

规则：单元在头部/热区 → 照旧；否则在"现有路线（2/3 码或子词）"与"MiniMind 子词切分"之间取 token 少的；MiniMind 切分含 unk 则不可用。

| 留出集 | 现有 token | +MiniMind 兜底 | 变化 | MiniMind 兜底胜出的单元数 |
|---|---|---|---|---|
| zh_ufw | 2099106 | 2097472 | -0.1% | 1226 |
| en_ufw | 1279659 | 1278715 | -0.1% | 862 |
| zh_wiki | 1136559 | 1135612 | -0.1% | 928 |
| code_stack | 5328648 | 5321762 | -0.1% | 4620 |
| code_repo | 529492 | 528577 | -0.2% | 269 |
| zh_mm | 642747 | 642628 | -0.0% | 96 |
| mm_tail | 616972 | 616790 | -0.0% | 165 |
| en_mm | 533626 | 533459 | -0.0% | 153 |
| zh_sft | 255522 | 255443 | -0.0% | 70 |
| en_gut | 276793 | 276747 | -0.0% | 40 |
| xlang | 735561 | 728667 | -0.9% | 6506 |

样例：MiniMind 对未登录英文词 / 代码标识符的切分

- `resighted` → 3 token：'res' | 'ight' | 'ed'
- `tarinfo` → 5 token：'t' | 'ar' | 'in' | 'f' | 'o'
- `IPv4Network` → 7 token：'I' | 'P' | 'v' | '4' | 'N' | 'et' | 'work'
- `srcStride` → 6 token：'s' | 'r' | 'c' | 'St' | 'r' | 'ide'
- `counterintuitively` → 6 token：'cou' | 'nter' | 'int' | 'u' | 'itive' | 'ly'
- `hyperparameter` → 7 token：'h' | 'y' | 'per' | 'par' | 'am' | 'et' | 'er'
- `self.traverse` → 6 token：'self' | '.' | 't' | 'ra' | 'vers' | 'e'
- `woocommerce` → 6 token：'w' | 'o' | 'oc' | 'omm' | 'er' | 'ce'
- `transformer` → 4 token：'t' | 'rans' | 'form' | 'er'
- `Tokenizers` → 5 token：'T' | 'ok' | 'en' | 'iz' | 'ers'
