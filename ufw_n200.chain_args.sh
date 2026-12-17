#!/bin/bash
# ufw_n200.chain_args.sh — UFW-N200：GM-6 + S-EST n-gram 表 200M（1,562,500 行 × 128，主机 RAM 常驻；每 token 读 4 行：
#   2-gram × 2 哈希 + 3-gram × 2 哈希），Layer 1 后上下文门控融合；第 1 层 FFN 2016 → 1824 以满足「激活参数 ≤ GM-6」
#   （实测 105,900,158 = GM-6 −49,152）。与阶段一的 200M 表同一配置，数据量是当时的 7.4 倍。
#   其余与 UFW-A 逐项相同（种子 2024、span 23）。表学习率 3e-3（与阶段一相同）。只杀守门同 UFW-1。
cd /mnt/f/OpenASH2605
exec bash chain_ufw.sh ufw_n200 --model sest --sest_rows 1562500 --sest_shrink 1824 --lr_sest 3e-3 \
    --train_parts 1-9 --val_part 10 --epochs 0.5 \
    --lr 3e-4 --warmup 2000 --min_frac 0.1 --batch_size 32 --seq_len 384 \
    --eval_every 5000 --full_every 25000 --save_every 10000 --val_windows 1024 --init_seed 2024 --span_seed 23 \
    --ref_log /mnt/e/OpenASH_loom/ufw_a/log.jsonl --ref_kill_step 50000 --ref_kill_frac 1.05
