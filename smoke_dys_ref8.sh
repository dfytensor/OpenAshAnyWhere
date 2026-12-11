#!/bin/bash
# smoke_dys_ref8.sh — 默认种子路径逐位不变的对照（八开关）：完全照 FAIR 冒烟的 dy 臂（smoke_fair.sh：八个加速开关、--steps 160000、
#   --stop_after 300）以种子 2024 跑 300 步，七个数字必须与 smoke_fair_v53dy.out 逐位相同（10.198 / 8.757 / 6.006 / 5.322；
#   第 200 步的验证 4.7989 / 4.7781 / 4.7848）。GPU 空闲时约 3 分钟。
#   dyR 自己的训练路径是 LEAN-2 的六开关（与 dy@80k 相同）；那一条路径的参照是 full_v53dy_80k_wsl.log 里第 1/100/200/300 步的 loss
#   （smoke_dys.sh 2024），不能拿八开关的验证值去比六开关的运行。
cd /mnt/f/OpenASH2605
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OPENASH_CE_BF16_BWD=1 OPENASH_TRITON_FUSE=1 OPENASH_FLA_BF16_IN=1 OPENASH_CE_BF16_GEMM=1 OPENASH_TRITON_FUSE2=1 OPENASH_TRITON_FUSE3=1
export OPENASH_TRITON_FUSE4=1 OPENASH_TRITON_FUSE5=1 OPENASH_CE_FWD_CHUNK=1024 OPENASH_CE_BWD_CHUNK=4096
out=/mnt/f/OpenASH2605/_smoke_dys_ref8
rm -rf "$out"
wsl_venv/bin/python -u train_ab.py --arch v53dy --steps 160000 --stop_after 300 --warmup 800 --eval_every 200 \
    --resume_every 300 --anchor_lambda 3e-6 --seq_len 384 --batch_size 32 --fused_adam --eval_lengths 1024,2048 \
    --data minimind_data/pretrain_cached_1270238_384.pt --out "$out" > smoke_dys_ref8_train.out 2>&1
rc=$?
rm -rf "$out"
grep -E 'step +(1|100|200|300) \||>> val|stop_after|Traceback|Error' smoke_dys_ref8_train.out | tail -10
exit $rc
