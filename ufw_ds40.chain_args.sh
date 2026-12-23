#!/bin/bash
# ufw_ds40.chain_args.sh — 从 UFW_DS20 的终点接着训（UFW-D40 配对）：在 21 个没见过的分片（019、021–040，共 11,973,305,897 token）上再走一遍，
#   971,858 步。--init_resume_from 载入上一段结束时的续训档：步号连续，学习率计划与数据顺序重新开始。
#   峰值学习率 3e-4：按预注册规则取 UFW-LR 的判读结果（若采用更高的学习率，须在发射前改这里并提交）。机械判读：verdict_ds40.py。
cd /mnt/f/OpenASH2605
exec bash chain_ufw.sh ufw_ds40 --model pkm --num_layers 10 --pkm_layers 3,5,7,9 --pkm_side 512 --pkm_dv 512 --pkm_k 8 \
    --pkm_shrink 1504 --pkm_opt_dtype bf16 --lr_pkm 1e-3 \
    --train_parts 19,21-40 --val_part 10 --steps 971858 --snapshot_every 100000 \
    --init_resume_from /mnt/e/OpenASH_loom/ufw_ds20/resume.pt \
    --lr 3e-4 --warmup 2000 --min_frac 0.1 --batch_size 32 --seq_len 384 \
    --eval_every 5000 --full_every 25000 --save_every 10000 --val_windows 1024 --init_seed 2024 --span_seed 23
