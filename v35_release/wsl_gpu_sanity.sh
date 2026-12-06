#!/bin/bash
# wsl_gpu_sanity.sh — WSL 升级后的只读体检（约 30 秒）：内核版本、虚拟机运行时长、GPU 是否可见、torch 能否在 GPU 上算一次矩阵乘。
#   设 WSL_SANITY_FLA=1 时另跑一次 FLA 的 chunk_gated_delta_rule 最小用例（新形状会触发 Triton 编译，CPU 重负载；训练在跑时不要开）。
cd /mnt/f/OpenASH2605
echo "=== $(date '+%F %T') | VM uptime: $(uptime | sed 's/.*up //; s/,.*load.*//') | kernel $(uname -r) ==="
echo "=== driver / GPU ==="
nvidia-smi --query-gpu=name,driver_version,memory.used,memory.total --format=csv,noheader 2>&1 | head -2
echo "=== torch on GPU ==="
wsl_venv/bin/python - <<'EOF' 2>&1 | grep -v -E "warning|include|define|note:|\^~|remark:|in file|from /"
import os
import sys
import torch

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
ok = torch.cuda.is_available()
print('torch', torch.__version__, '| cuda', torch.version.cuda, '| available', ok, '| device', torch.cuda.get_device_name(0) if ok else '-')
if ok:
    x = torch.randn(4096, 4096, device='cuda')
    torch.cuda.synchronize()
    print('matmul check:', float((x @ x).sum()))
if os.environ.get('WSL_SANITY_FLA', '0') == '1' and ok:
    try:
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule
        q = torch.randn(2, 128, 8, 96, device='cuda', dtype=torch.bfloat16, requires_grad=True)
        o, s = chunk_gated_delta_rule(q=q, k=q, v=q, g=torch.zeros(2, 128, 8, device='cuda', dtype=torch.bfloat16),
                                      beta=torch.ones(2, 128, 8, device='cuda', dtype=torch.bfloat16), output_final_state=True)
        o.sum().backward()
        torch.cuda.synchronize()
        print('fla chunk_gated_delta_rule fwd+bwd: OK', tuple(o.shape))
    except Exception as e:
        print('fla chunk_gated_delta_rule FAILED:', repr(e)[:200])
else:
    print('fla check skipped (set WSL_SANITY_FLA=1 to run)')
print('WSL GPU SANITY DONE')
EOF
