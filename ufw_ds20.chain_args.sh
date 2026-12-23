#!/bin/bash
# ufw_ds20.chain_args.sh — UFW-DS20：DS10 配方原样（10 层骨干 + 4 个 PKM 挂第 3、5、7、9 层，5.37 亿值参数，矩 bf16，活跃 176,280,770），
#   数据再翻一倍：训练分片 1–9 + 11–19 共 18 片走满一遍（832,731 步 = 10.23B token，是 DS10 的 2.0001 倍）；分片 010 仍作留出，020 不用。
#   先于 DA20 发射（偏离上一轮「稠密先行」的协议，REPORT 已明码记录）：中途守门对着上一轮的稠密参照 DA10——
#   第 50,000 步 ppl@384 > DA10 同步数值 × 1.05（= 27.4156）即终止。
#   快照 --snapshot_every 100000：按原行为 83 万步要存 34 份权重快照（PKM 版约 57 GB），E: 盘放不下；续训档节奏不变。
cd /mnt/f/OpenASH2605
exec bash chain_ufw.sh ufw_ds20 --model pkm --num_layers 10 --pkm_layers 3,5,7,9 --pkm_side 512 --pkm_dv 512 --pkm_k 8 \
    --pkm_shrink 1504 --pkm_opt_dtype bf16 --lr_pkm 1e-3 \
    --train_parts 1-9,11-19 --val_part 10 --epochs 1.0 --snapshot_every 100000 \
    --lr 3e-4 --warmup 2000 --min_frac 0.1 --batch_size 32 --seq_len 384 \
    --eval_every 5000 --full_every 25000 --save_every 10000 --val_windows 1024 --init_seed 2024 --span_seed 23 \
    --ref_log /mnt/e/OpenASH_loom/ufw_da10/log.jsonl --ref_kill_step 50000 --ref_kill_frac 1.05
