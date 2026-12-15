#!/bin/bash
# ufw_c2.chain_args.sh — UFW-1 C 臂第二种子复现（PKM 643M）：仅初始化种子 2024 → 2025，数据顺序仍是 span 种子 23，
#   与 A（稠密）、C（第一种子）在同一步数上逐点可比。协议与 ufw_c 逐项相同。只杀守门同 UFW-1（第 50,000 步 ppl@384 > A 同步 × 1.05）。
cd /mnt/f/OpenASH2605
exec bash chain_ufw.sh ufw_c2 --model pkm --pkm_layers 1,2,3,4 --pkm_side 512 --pkm_dv 512 --pkm_k 8 --pkm_shrink 1536 --lr_pkm 1e-3 \
    --train_parts 1-9 --val_part 10 --epochs 0.5 \
    --lr 3e-4 --warmup 2000 --min_frac 0.1 --batch_size 32 --seq_len 384 \
    --eval_every 5000 --full_every 25000 --save_every 10000 --val_windows 1024 --init_seed 2025 --span_seed 23 \
    --ref_log /mnt/e/OpenASH_loom/ufw_a/log.jsonl --ref_kill_step 50000 --ref_kill_frac 1.05
