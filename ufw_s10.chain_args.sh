#!/bin/bash
# ufw_s10.chain_args.sh — UFW-S10：10 层骨干上换一种挂法。与 ufw_p10 唯一的不同是 4 个记忆层挂的位置：
#   第 3、5、7、9 层（间隔一层，覆盖后半段并含最后一层），而不是第 1–4 层。盘上部分不变（4 个 PKM，n_side 512，
#   共 536,870,912 值参数；矩 bf16），这些层 FFN 2016 → 1504，活跃参数 176,280,770（与 P10 相同，A10 −0.146%）。
#   只杀守门：第 50,000 步 ppl@384 > A10 同步数值 × 1.05 即终止。
cd /mnt/f/OpenASH2605
exec bash chain_ufw.sh ufw_s10 --model pkm --num_layers 10 --pkm_layers 3,5,7,9 --pkm_side 512 --pkm_dv 512 --pkm_k 8 \
    --pkm_shrink 1504 --pkm_opt_dtype bf16 --lr_pkm 1e-3 \
    --train_parts 1-9 --val_part 10 --epochs 0.5 \
    --lr 3e-4 --warmup 2000 --min_frac 0.1 --batch_size 32 --seq_len 384 \
    --eval_every 5000 --full_every 25000 --save_every 10000 --val_windows 1024 --init_seed 2024 --span_seed 23 \
    --ref_log /mnt/e/OpenASH_loom/ufw_a10/log.jsonl --ref_kill_step 50000 --ref_kill_frac 1.05
