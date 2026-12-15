#!/bin/bash
# ufw_s256.chain_args.sh — UFW-S256 规模效应第一步：把乘积键记忆表缩小 4 倍（n_side 512 → 256：每层 65,536 行 × 512，
#   4 层共 134.2M 值参数 = 0.25 × UFW-1 的 C 臂），其余与 ufw_c 逐项相同（同种子 2024、同数据顺序、同学习率）。
#   读数：增益相对表大小是否饱和。只杀守门同 UFW-1。
cd /mnt/f/OpenASH2605
exec bash chain_ufw.sh ufw_s256 --model pkm --pkm_layers 1,2,3,4 --pkm_side 256 --pkm_dv 512 --pkm_k 8 --pkm_shrink 1536 --lr_pkm 1e-3 \
    --train_parts 1-9 --val_part 10 --epochs 0.5 \
    --lr 3e-4 --warmup 2000 --min_frac 0.1 --batch_size 32 --seq_len 384 \
    --eval_every 5000 --full_every 25000 --save_every 10000 --val_windows 1024 --init_seed 2024 --span_seed 23 \
    --ref_log /mnt/e/OpenASH_loom/ufw_a/log.jsonl --ref_kill_step 50000 --ref_kill_frac 1.05
