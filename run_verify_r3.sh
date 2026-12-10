#!/bin/bash
# run_verify_r3.sh — 核实审查意见第 3 条（CPU，纯 torch）。
cd /mnt/f/OpenASH2605
CUDA_VISIBLE_DEVICES="" wsl_venv/bin/python -u /mnt/c/Users/Administrator/AppData/Local/Temp/opencode/verify_r3.py 2>&1 | tail -16
