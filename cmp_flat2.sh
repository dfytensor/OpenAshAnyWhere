#!/bin/bash
# cmp_flat2.sh — 当前（第二次变坏的）重建文件 对 CORRUPT 文件（= 正确内容 + 已知的 2 处翻转）逐字节比对
CUR=/mnt/e/OpenASH_loom/fastdata/stream_c25cb8320d35846f.pt
OLD=/mnt/e/OpenASH_loom/fastdata/CORRUPT_stream_c25cb8320d35846f.pt
cd /mnt/f/OpenASH2605
cmp -l "$CUR" "$OLD" > cmp_flat2_diff.txt 2>&1
echo "differing bytes (current vs first-corrupt): $(wc -l < cmp_flat2_diff.txt)"
head -20 cmp_flat2_diff.txt
wsl_venv/bin/python - <<'EOF'
import torch
cur = torch.load('/mnt/e/OpenASH_loom/fastdata/stream_c25cb8320d35846f.pt', map_location='cpu', weights_only=True)
bad = (cur < 0) | (cur >= 23004)
print('current rebuilt-in-place file: tokens %d | invalid token ids: %d | at indices %s' % (
    cur.numel(), int(bad.sum()), bad.nonzero().flatten()[:10].tolist()))
for i in [184714776, 184714780]:
    print('  token[%d] = %d  (correct values: 18964 / 21823)' % (i, int(cur[i])))
EOF
