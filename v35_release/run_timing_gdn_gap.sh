#!/bin/bash
# run_timing_gdn_gap.sh — dmk / dmn 对 GDN 的同进程交替计时（timing_gdn_gap.py；GPU 空闲时约 3 分钟）。
#   开关 = 全部八个（2026-12-08 第五批之后的生产配置）。输出 timing_gdn_gap.out。
#   2026-12-08 更正：上一版被以 ascii 编码回写，中文注释成了乱码，且注释与 cd 被并到同一行（脚本其实没有切目录，
#   只是碰巧在正确的工作目录下被调用）。本版恢复 UTF-8 并补上 cd。
cd /mnt/f/OpenASH2605
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
if pgrep -f "[w]sl_venv/bin/python" > /dev/null; then echo "REFUSING: another job of ours is running"; pgrep -af "[w]sl_venv/bin/python" | cut -c1-100; exit 3; fi
export OPENASH_CE_BF16_BWD=1 OPENASH_TRITON_FUSE=1 OPENASH_FLA_BF16_IN=1 OPENASH_CE_BF16_GEMM=1 OPENASH_TRITON_FUSE2=1 OPENASH_TRITON_FUSE3=1
export OPENASH_TRITON_FUSE4=1 OPENASH_TRITON_FUSE5=1 OPENASH_CE_FWD_CHUNK=1024 OPENASH_CE_BWD_CHUNK=4096
wsl_venv/bin/python -u timing_gdn_gap.py > timing_gdn_gap.out 2>&1
echo "exit=$?"
grep -v -E 'warning|include|define|note:|\^~|remark:|in file|from /|_warn_once' timing_gdn_gap.out
