#!/bin/bash
# ufw_ds10.chain_args.sh — UFW-DS10：S10 配方（10 层骨干 + 4 个 PKM 分散挂第 3、5、7、9 层，536,870,912 值参数，矩 bf16；
#   这些层 FFN 1504，活跃参数 176,280,770）在 2 倍数据上（9 个分片走满一遍，416,353 步 = 5.13B token）。
#   学习率、数据顺序、种子与 UFW-DA10 相同。只杀守门：第 50,000 步 ppl@384 > DA10 同步数值 × 1.05 即终止。
cd /mnt/f/OpenASH2605
exec bash chain_ufw.sh ufw_ds10 --model pkm --num_layers 10 --pkm_layers 3,5,7,9 --pkm_side 512 --pkm_dv 512 --pkm_k 8 \
    --pkm_shrink 1504 --pkm_opt_dtype bf16 --lr_pkm 1e-3 \
    --train_parts 1-9 --val_part 10 --epochs 1.0 \
    --lr 3e-4 --warmup 2000 --min_frac 0.1 --batch_size 32 --seq_len 384 \
    --eval_every 5000 --full_every 25000 --save_every 10000 --val_windows 1024 --init_seed 2024 --span_seed 23 \
    --ref_log /mnt/e/OpenASH_loom/ufw_da10/log.jsonl --ref_kill_step 50000 --ref_kill_frac 1.05
