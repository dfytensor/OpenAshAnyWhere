#!/bin/bash
# gpu_check2.sh — 「device not ready」排查：带不带 expandable_segments 各分配 1 GB 并做矩阵乘，再跑一次 FLA 的 chunk_gated_delta_rule。
cd /mnt/f/OpenASH2605
for cfg in "" "expandable_segments:True"; do
  echo "--- PYTORCH_CUDA_ALLOC_CONF='$cfg' ---"
  PYTORCH_CUDA_ALLOC_CONF="$cfg" wsl_venv/bin/python - <<'EOF'
import torch
try:
    a = torch.randn(256 * 1024 * 1024 // 4, device='cuda')      # 1 GB
    x = torch.randn(256, 256, device='cuda')
    print('alloc+matmul ok', float((x @ x).sum().item()), round(a.float().mean().item(), 4))
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule
    q = torch.randn(2, 37, 3, 256, device='cuda')
    o, _ = chunk_gated_delta_rule(q=q, k=q, v=q, g=torch.zeros(2, 37, 3, device='cuda'), beta=torch.ones(2, 37, 3, device='cuda'),
                                  initial_state=None, output_final_state=False, use_qk_l2norm_in_kernel=False)
    torch.cuda.synchronize()
    print('fla ok', tuple(o.shape), float(o.float().abs().mean().item()))
    del a
    torch.cuda.synchronize()
except Exception as e:
    print('ERROR:', repr(e))
EOF
done
nvidia-smi --query-gpu=memory.used,utilization.gpu,temperature.gpu,pstate --format=csv,noheader
