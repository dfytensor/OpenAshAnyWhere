#!/bin/bash
# ufw_c.chain_args.sh — UFW-C：GM-6 + 等活跃参数门控乘积键记忆层 PKM（Layer 1..4 各 512²×512 = 134.2M 值参数，
#   同步缩这 4 层 FFN 2016→1536；活跃参数 105.99M ≈ GM-6 105.95M，活跃 FLOPs 齐平；总参数 642.86M = 6.07× GM-6）。
#   与 UFW-A 逐项相同的协议（同数据顺序、同步数、同主学习率）；稀疏值表学习率 1e-3（与主干同余弦衰减）。
#   只杀守门：第 50,000 步的留出 ppl@384 若高于 UFW-A 同步数值 × 1.05，即终止（等 FLOPs 架构不允许多走弯路）。
cd /mnt/f/OpenASH2605
exec bash chain_ufw.sh ufw_c --model pkm --pkm_layers 1,2,3,4 --pkm_side 512 --pkm_dv 512 --pkm_k 8 --pkm_shrink 1536 --lr_pkm 1e-3 \
    --train_parts 1-9 --val_part 10 --epochs 0.5 \
    --lr 3e-4 --warmup 2000 --min_frac 0.1 --batch_size 32 --seq_len 384 \
    --eval_every 5000 --full_every 25000 --save_every 10000 --val_windows 1024 --init_seed 2024 --span_seed 23 \
    --ref_log /mnt/e/OpenASH_loom/ufw_a/log.jsonl --ref_kill_step 50000 --ref_kill_frac 1.05
