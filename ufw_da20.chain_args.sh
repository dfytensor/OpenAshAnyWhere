#!/bin/bash
# ufw_da20.chain_args.sh — UFW-DA20：DA10 配方原样（10 层稠密，176,538,810），训练分片 1–9 + 11–19 共 18 片走满一遍（832,731 步），
#   与 DS20 同数据、同步数、同种子、同学习率，是 DS20 的稠密参照。在 DS20 之后发射。
#   只杀守门：第 50,000 步 ppl@384 > DA10 同步数值 × 1.05（= 27.4156）即终止（不是配对比较）。
cd /mnt/f/OpenASH2605
exec bash chain_ufw.sh ufw_da20 --model gm6 --num_layers 10 --train_parts 1-9,11-19 --val_part 10 --epochs 1.0 --snapshot_every 100000 \
    --lr 3e-4 --warmup 2000 --min_frac 0.1 --batch_size 32 --seq_len 384 \
    --eval_every 5000 --full_every 25000 --save_every 10000 --val_windows 1024 --init_seed 2024 --span_seed 23 \
    --ref_log /mnt/e/OpenASH_loom/ufw_da10/log.jsonl --ref_kill_step 50000 --ref_kill_frac 1.05
