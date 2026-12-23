#!/bin/bash
# ufw_lr3e4.chain_args.sh — 学习率筛选（UFW-LR）三臂之一：A 配方的 5 层稠密骨干，只跑 104,088 步 = 1.28B token（A 的学习率计划长度的一半），
#   只改峰值学习率（3e-4）。参照臂是 ufw_lr3e4（3e-4，一直沿用的值）。机械判读：verdict_lr.py。
cd /mnt/f/OpenASH2605
exec bash chain_ufw.sh ufw_lr3e4 --model gm6 --train_parts 1-9 --val_part 10 --steps 104088 --snapshot_every 100000 \
    --lr 3e-4 --warmup 2000 --min_frac 0.1 --batch_size 32 --seq_len 384 \
    --eval_every 5000 --full_every 25000 --save_every 10000 --val_windows 1024 --init_seed 2024 --span_seed 23
