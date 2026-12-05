#!/bin/bash
# run_diff_resume_dmuon.sh — CPU only（不占 GPU）；DMUON 导入在 build 时并不需要
cd /mnt/f/OpenASH2605
export CUDA_VISIBLE_DEVICES=""
wsl_venv/bin/python diff_resume_dmuon.py 2>&1 | grep -v -E "warning|include|define|note:|\^~|remark:|in file|from /"
