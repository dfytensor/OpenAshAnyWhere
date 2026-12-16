#!/bin/bash
# ufw_b800.chain_args.sh — UFW-B800 规模效应第三步：乘积键记忆表 n_side 512 → 800（每层 640,000 行 × 512，
#   4 层共 1,311.4M 值参数 = 2.44 × UFW-1 的 C 臂），值表 Adam 矩用 bf16 存储（V 仍为 fp32），
#   FFN 1536 → 1472 以满足「激活参数 ≤ GM-6」的硬规则（实测 105,691,270 = GM-6 −0.24%）。
#   其余与 ufw_c 逐项相同（种子 2024、span 23、同学习率）。只杀守门同 UFW-1。发射前提：UFW-E16 等价性检验通过。
cd /mnt/f/OpenASH2605
exec bash chain_ufw.sh ufw_b800 --model pkm --pkm_layers 1,2,3,4 --pkm_side 800 --pkm_dv 512 --pkm_k 8 --pkm_shrink 1472 --lr_pkm 1e-3 --pkm_opt_dtype bf16 \
    --train_parts 1-9 --val_part 10 --epochs 0.5 \
    --lr 3e-4 --warmup 2000 --min_frac 0.1 --batch_size 32 --seq_len 384 \
    --eval_every 5000 --full_every 25000 --save_every 10000 --val_windows 1024 --init_seed 2024 --span_seed 23 \
    --ref_log /mnt/e/OpenASH_loom/ufw_a/log.jsonl --ref_kill_step 50000 --ref_kill_frac 1.05
