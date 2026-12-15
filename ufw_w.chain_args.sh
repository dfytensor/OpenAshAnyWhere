#!/bin/bash
# ufw_w.chain_args.sh — UFW-W 正对照：稠密 GM-6 把 FFN 2016 → 4096（129,910,910 参数，+22.6%；FFN 部分 MACs +103%）。
#   与 UFW-A 逐项相同的协议（同数据顺序、同步数、同学习率计划、同评测）。**不是候选臂**：它的活跃参数和 FLOPs 都超过 GM-6，
#   只用来把稀疏臂（UFW-1 的 PKM）的领先幅度换算成「相当于多给多少稠密算力」。预注册见 REPORT_v35.md「UFW-W」。
cd /mnt/f/OpenASH2605
exec bash chain_ufw.sh ufw_w --model gm6 --ffn_inter 4096 --train_parts 1-9 --val_part 10 --epochs 0.5 \
    --lr 3e-4 --warmup 2000 --min_frac 0.1 --batch_size 32 --seq_len 384 \
    --eval_every 5000 --full_every 25000 --save_every 10000 --val_windows 1024 --init_seed 2024 --span_seed 23
