#!/bin/bash
# diag_after_crash.sh — 崩溃后的环境体检：GPU 上跑一个小算子确认 CUDA 栈正常；轻量 9p 延迟测试（20 次 stat，不再做重 I/O）
cd /mnt/f/OpenASH2605
echo "now: $(date '+%F %T')"
echo "=== CUDA sanity (matmul on GPU, small) ==="
wsl_venv/bin/python - <<'EOF' 2>&1 | grep -v -i -E "warning|include|define|__triton|POSIX|pyconfig|features.h|in file|from /"
import torch, time
x = torch.randn(4096, 4096, device='cuda', dtype=torch.bfloat16)
torch.cuda.synchronize(); t = time.time()
for _ in range(20):
    y = x @ x
torch.cuda.synchronize()
print('cuda ok | device', torch.cuda.get_device_name(0), '| 20 matmuls 4096^2 bf16: %.1f ms | checksum %.3f | mem allocated %.0f MB' % ((time.time() - t) * 1e3, y.float().sum().item(), torch.cuda.memory_allocated() / 1e6))
free, total = torch.cuda.mem_get_info()
print('gpu mem: free %.1f GB of %.1f GB' % (free / 1e9, total / 1e9))
EOF
echo "=== 9p latency: 20 x stat on /mnt/f and /mnt/e (light) ==="
( time ( for i in $(seq 20); do stat -c %s /mnt/f/OpenASH2605/train_ab.py > /dev/null; done ) ) 2>&1 | grep real
( time ( for i in $(seq 20); do stat -c %s /mnt/e/OpenASH_loom/scale4_status.txt > /dev/null; done ) ) 2>&1 | grep real
echo "=== leftover procs ==="; pgrep -fa "chain_scale4|train_ab.py|train_gdn160k|bench_longrange" | grep -v pgrep | cut -c1-80
echo "=== dms output dir ==="; ls -la /mnt/e/OpenASH_loom/full_v53dms_160k/ 2>/dev/null | tail -n +2 | cut -c1-100
