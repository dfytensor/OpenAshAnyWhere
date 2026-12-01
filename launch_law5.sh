#!/bin/bash
# launch_law5.sh — 定律 #5 第 (a) 层：HEAD 版（无移位开关）对 工作区版（开关默认关闭），v53dms 与 v53dms8 在 dms@160k 权重下逐位一致
cd /mnt/f/OpenASH2605
rm -f open_ash_v3_head.py
bash run_py.sh regress_dm_heads.py
