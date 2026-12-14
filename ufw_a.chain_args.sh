#!/bin/bash
# ufw_a.chain_args.sh — UFW-A：GM-6（稠密，105.95M）在 Ultra-FineWeb-zh 分片 1–9 上训练 2.56B token。
#   数据 = 这 9 个分片全部不重叠窗口（约 1,335 万个）按固定随机顺序（span 种子 23）走前一半（--epochs 0.5，约 20.9 万步）；
#   留出 = 分片 010。协议：bs32 × 384、lr 3e-4（warmup 2000，余弦到峰值的 0.1）、AdamW(0.9, 0.95, wd 0.01)、bf16、裁剪 1.0。
#   完整评测（三个长度 + 召回 + 存检查点）每 25,000 步一次（约 3.07 亿 token）。预注册见 REPORT_v35.md「UFW-1」。
cd /mnt/f/OpenASH2605
exec bash chain_ufw.sh ufw_a --model gm6 --train_parts 1-9 --val_part 10 --epochs 0.5 \
    --lr 3e-4 --warmup 2000 --min_frac 0.1 --batch_size 32 --seq_len 384 \
    --eval_every 5000 --full_every 25000 --save_every 10000 --val_windows 1024 --init_seed 2024 --span_seed 23
