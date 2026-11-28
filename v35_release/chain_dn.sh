#!/bin/bash
# chain_dn.sh — MEM 永久头消融 dn@80k（dms@80k 的真实配方 + mem_heads=0；协议与 dms@80k 相同：bs32）
cd /mnt/f/OpenASH2605
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
ROOT=/mnt/e/OpenASH_loom
out="$ROOT/full_v53dn_80k"
mkdir -p "$out"
echo "dn start $(date '+%F %T')" > "$ROOT/dn_status.txt"
wsl_venv/bin/python -u train_ab.py --arch v53dn --steps 80000 --warmup 800 --eval_every 8000 \
    --anchor_lambda 3e-6 --seq_len 384 --batch_size 32 \
    --data minimind_data/pretrain_cached_1270238_384.pt --out "$out" \
    > "$ROOT/full_v53dn_80k_wsl.log" 2>&1
echo "dn exit=$? $(date '+%F %T')" >> "$ROOT/dn_status.txt"
