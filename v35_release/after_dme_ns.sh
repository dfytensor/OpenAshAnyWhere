#!/bin/bash
# after_dme_ns.sh — 等 dme_ns@40k 训练结束后自动执行：官方四探针 → 预注册判读 → （GPU 空闲后）torch.compile 实验重跑
# 只有训练正常退出（exit=0）才继续
cd /mnt/f/OpenASH2605
ROOT=/mnt/e/OpenASH_loom
ST="$ROOT/after_dme_ns_status.txt"
while ! grep -q "dme_ns exit=" "$ROOT/dme_ns_status.txt" 2>/dev/null; do sleep 60; done
rc=$(grep -oE "dme_ns exit=[0-9]+" "$ROOT/dme_ns_status.txt" | tail -1 | grep -oE "[0-9]+$")
echo "after_dme_ns: training exit=$rc at $(date '+%F %T')" > "$ST"
if [ "$rc" != "0" ]; then
  echo "after_dme_ns: training did not exit cleanly - NOT running the bench" >> "$ST"
  exit 1
fi
sleep 20
bash run_dme_ns_bench.sh > probe_dme_ns_bench.run 2>&1
echo "after_dme_ns: bench rc=$? $(date '+%F %T')" >> "$ST"
wsl_venv/bin/python -u verdict_dme_ns.py > verdict_dme_ns.out 2>&1
echo "after_dme_ns: verdict rc=$? $(date '+%F %T')" >> "$ST"
echo "after_dme_ns: DONE $(date '+%F %T')" >> "$ST"
# GPU 已空闲：重跑此前为让出 GPU 被终止的 torch.compile 实验（结果见 speed_bench.status / speed_bench_compile.out）
bash run_speed_bench.sh compile reduce-overhead
cp speed_bench.out speed_bench_compile.out
echo "compile exit line (rerun 2): $(tail -1 speed_bench_compile.out)" >> speed_bench.status
echo "run_speed5 done $(date '+%F %T')" >> speed_bench.status
