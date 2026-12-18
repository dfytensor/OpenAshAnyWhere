#!/bin/bash
# ufw_p10.chain_args.sh — UFW-P10：10 层骨干（176,538,810 激活参数的 A10 配方）+ 与 UFW-1 的 C 臂相同的盘上部分
#   （Layer 1–4 各挂一个 PKM，n_side 512，共 536,870,912 值参数；矩 bf16）。这 4 层 FFN 2016 → 1504，
#   使活跃参数不超过参照臂 A10（实测 176,280,770 = A10 −0.146%）。学习率、数据、种子与 A10 相同。
#   只杀守门：第 50,000 步 ppl@384 > A10 同步数值 × 1.05 即终止。
cd /mnt/f/OpenASH2605
exec bash chain_ufw.sh ufw_p10 --model pkm --num_layers 10 --pkm_layers 1,2,3,4 --pkm_side 512 --pkm_dv 512 --pkm_k 8 \
    --pkm_shrink 1504 --pkm_opt_dtype bf16 --lr_pkm 1e-3 \
    --train_parts 1-9 --val_part 10 --epochs 0.5 \
    --lr 3e-4 --warmup 2000 --min_frac 0.1 --batch_size 32 --seq_len 384 \
    --eval_every 5000 --full_every 25000 --save_every 10000 --val_windows 1024 --init_seed 2024 --span_seed 23 \
    --ref_log /mnt/e/OpenASH_loom/ufw_a10/log.jsonl --ref_kill_step 50000 --ref_kill_frac 1.05
