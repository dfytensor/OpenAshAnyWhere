#!/bin/bash
# ufw_b.chain_args.sh — UFW-B：GM-6 + S-EST 1B（主机 RAM 常驻的多尺度稀疏记忆表，7,864,320 × 128），
#   与 UFW-A 逐项相同的协议（同数据顺序、同步数、同主学习率）；表的学习率 3e-3（与阶段一相同）。
#   只杀守门：第 50,000 步的留出 ppl@384 若高于 UFW-A 同步数值 × 1.10，即终止。
cd /mnt/f/OpenASH2605
exec bash chain_ufw.sh ufw_b --model sest --sest_rows 7864320 --lr_sest 3e-3 --train_parts 1-9 --val_part 10 --epochs 0.5 \
    --lr 3e-4 --warmup 2000 --min_frac 0.1 --batch_size 32 --seq_len 384 \
    --eval_every 5000 --full_every 25000 --save_every 10000 --val_windows 1024 --init_seed 2024 --span_seed 23 \
    --ref_log /mnt/e/OpenASH_loom/ufw_a/log.jsonl --ref_kill_step 50000 --ref_kill_frac 1.10
