#!/bin/bash
# after_dn.sh — 等 dn@80k 训练结束后自动执行：官方四探针 → 解码一致性/O(1) → 预注册判据
# 只有训练正常退出（exit=0）才继续；全部输出写入仓库目录（WSL 的 /tmp 会被清空）
cd /mnt/f/OpenASH2605
ROOT=/mnt/e/OpenASH_loom
ST="$ROOT/after_dn_status.txt"
while ! grep -q "dn exit=" "$ROOT/dn_status.txt" 2>/dev/null; do sleep 60; done
rc=$(grep -oE "dn exit=[0-9]+" "$ROOT/dn_status.txt" | tail -1 | grep -oE "[0-9]+$")
echo "after_dn: training exit=$rc at $(date '+%F %T')" > "$ST"
if [ "$rc" != "0" ]; then
  echo "after_dn: training did not exit cleanly - NOT running the bench" >> "$ST"
  exit 1
fi
sleep 20
echo "after_dn: bench start $(date '+%F %T')" >> "$ST"
bash run_dn80k_bench.sh > probe_dn80k_bench.run 2>&1
echo "after_dn: bench rc=$? $(date '+%F %T')" >> "$ST"
DECODE_MODELS="dn@80k:v53dn:$ROOT/full_v53dn_80k/model.pt" bash run_test_loom_decode.sh test_dn_decode.out > test_dn_decode.run 2>&1
echo "after_dn: decode test rc=$? $(date '+%F %T')" >> "$ST"
wsl_venv/bin/python -u verdict_dn.py > verdict_dn.out 2>&1
echo "after_dn: verdict rc=$? $(date '+%F %T')" >> "$ST"
echo "after_dn: DONE" >> "$ST"
