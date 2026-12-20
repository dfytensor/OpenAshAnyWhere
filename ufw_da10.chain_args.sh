#!/bin/bash
# ufw_da10.chain_args.sh — UFW-DA10：A10 配方（10 层稠密，176,538,810 活跃参数）在 2 倍数据上：
#   9 个分片走满一遍（--epochs 1.0，416,353 步 = 5.13B token）。其余与 UFW-A10 逐项相同。留出仍为分片 010。无守门。
cd /mnt/f/OpenASH2605
exec bash chain_ufw.sh ufw_da10 --model gm6 --num_layers 10 --train_parts 1-9 --val_part 10 --epochs 1.0 \
    --lr 3e-4 --warmup 2000 --min_frac 0.1 --batch_size 32 --seq_len 384 \
    --eval_every 5000 --full_every 25000 --save_every 10000 --val_windows 1024 --init_seed 2024 --span_seed 23
