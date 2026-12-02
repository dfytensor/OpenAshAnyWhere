#!/bin/bash
# launch_regress_shift_decode.sh — 解码路径补齐后的定律 #5 + 解码一致性回归（与 dmk@160k 训练并行，显存上限 1.4GB）
cd /mnt/f/OpenASH2605
rm -f open_ash_v3_head.py
bash run_py.sh regress_shift_decode.py
