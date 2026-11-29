#!/bin/bash
# chain_dme_ns.sh — 散布初始化去混淆：dme_ns@40k（v53dme_ns = dme 的统一初值版）
# 协议与 dme@40k 逐项相同（bs32、40k 步、warmup 800、anchor 3e-6、每 4000 步验证、同数据同种子），
# 唯一差别 = kv_loga 初始化（dme@40k 为逐头散布，本跑为统一 γ=0.98）。checkpoint 写 E: 盘。
# 尚未发射：须用户裁定，且预注册成文之后才可启动。
cd /mnt/f/OpenASH2605
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
ROOT=/mnt/e/OpenASH_loom
out="$ROOT/full_v53dme_ns_40k"
mkdir -p "$out"
echo "dme_ns start $(date '+%F %T')" > "$ROOT/dme_ns_status.txt"
wsl_venv/bin/python -u train_ab.py --arch v53dme_ns --steps 40000 --warmup 800 --eval_every 4000 \
    --anchor_lambda 3e-6 --seq_len 384 --batch_size 32 \
    --data minimind_data/pretrain_cached_1270238_384.pt --out "$out" \
    > "$ROOT/full_v53dme_ns_40k_wsl.log" 2>&1
echo "dme_ns exit=$? $(date '+%F %T')" >> "$ROOT/dme_ns_status.txt"
