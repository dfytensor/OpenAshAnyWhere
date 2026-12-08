#!/bin/bash
# gpu_check.sh — GPU 是否可用：nvidia-smi 的一行状态 + 一次小的矩阵乘。
nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu --format=csv,noheader
cd /mnt/f/OpenASH2605
wsl_venv/bin/python - <<'EOF'
import torch
try:
    x = torch.ones(256, 256, device='cuda')
    print('cuda ok', float((x @ x).sum().item()), torch.cuda.is_available(), torch.cuda.mem_get_info()[0] // 2**20, 'MiB free')
except Exception as e:
    print('CUDA ERROR:', repr(e))
EOF
