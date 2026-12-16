#!/bin/bash
# ufw_e16.chain_args.sh — UFW-E16 等价性检验：与 ufw_c（n_side 512、FFN 1536、种子 2024、span 23）逐项相同，
#   仅把值表 Adam 矩的存储精度改为 bf16，并且只跑到第 25,000 步（学习率仍按 208,176 步的全程序列，所以与 C 同步可比）。
#   用途：在用 bf16 矩训练更大的表（UFW-B800）之前，确认矩的精度不改变训练轨迹。本臂不产生最终权重，BPB 阶段会跳过。
cd /mnt/f/OpenASH2605
exec bash chain_ufw.sh ufw_e16 --model pkm --pkm_layers 1,2,3,4 --pkm_side 512 --pkm_dv 512 --pkm_k 8 --pkm_shrink 1536 --lr_pkm 1e-3 --pkm_opt_dtype bf16 \
    --train_parts 1-9 --val_part 10 --steps 208176 --stop_after 25000 \
    --lr 3e-4 --warmup 2000 --min_frac 0.1 --batch_size 32 --seq_len 384 \
    --eval_every 5000 --full_every 25000 --save_every 100000 --val_windows 1024 --init_seed 2024 --span_seed 23
