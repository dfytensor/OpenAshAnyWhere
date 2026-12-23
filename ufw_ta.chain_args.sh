#!/bin/bash
# ufw_ta.chain_args.sh — UFW-TA：UFW-A 配方原封不动，只把分词器换成 OpenASHVoc2 u16（V = 65,536）。
#   参照臂（标尺），不是候选臂：模型 171,278,462 参数，比 GM-6 多 61.7%，多出的 65,329,152 全部是词嵌入与输出头（各 50,331,648，不共享）。
#   同样 208,176 步 = 2,558,066,688 token（--steps 显式写死，学习率计划的长度与 A 逐点相同）；同样的 token 数多覆盖 46% 的文本。
#   数据：同一批分片（训练 1–9，留出 010）用 u16 重新分词，3,948,159,279 token（初代的 0.6930 倍）；分词器产物固定副本，token 文件哈希已登记。
#   判据：同一批 512 篇留出文档上的 BPB 对 A 的 1.3180 低 >= 3.0%（<= 1.2785）才算「换分词器值得」（verdict_ta.py 机械执行）。
#   ppl 与召回跨分词器不可比：只记录，不判读，所以不设 ppl 中途守门。
cd /mnt/f/OpenASH2605
exec bash chain_ufw.sh ufw_ta --model gm6 --vocab_size 65536 --token_dir /mnt/f/OpenASH_data/ufw_zh_tokens_v2 \
    --train_parts 1-9 --val_part 10 --steps 208176 \
    --lr 3e-4 --warmup 2000 --min_frac 0.1 --batch_size 32 --seq_len 384 \
    --eval_every 5000 --full_every 25000 --save_every 10000 --val_windows 1024 --init_seed 2024 --span_seed 23
