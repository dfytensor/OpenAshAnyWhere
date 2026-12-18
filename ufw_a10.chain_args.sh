#!/bin/bash
# ufw_a10.chain_args.sh — UFW-A10：GM-6 配方加深到 10 层（176,538,810 激活参数），其余与 UFW-A 逐项相同。
#   它是「骨干变大之后盘上容量还有没有用」这对实验的参照臂（不是候选臂）。无守门。
cd /mnt/f/OpenASH2605
exec bash chain_ufw.sh ufw_a10 --model gm6 --num_layers 10 --train_parts 1-9 --val_part 10 --epochs 0.5 \
    --lr 3e-4 --warmup 2000 --min_frac 0.1 --batch_size 32 --seq_len 384 \
    --eval_every 5000 --full_every 25000 --save_every 10000 --val_windows 1024 --init_seed 2024 --span_seed 23
