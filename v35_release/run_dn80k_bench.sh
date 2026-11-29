#!/bin/bash
# run_dn80k_bench.sh — dn@80k（E: 盘）vs 内部对照 dms@80k / 对手 GDN@160k 的官方四探针
# 训练期间不得运行（显存会顶满）；结果归档到 v35_release/results/longrange_results_dn80k.json
cd /mnt/f/OpenASH2605
export CKPT_ROOT=/mnt/e/OpenASH_loom
if pgrep -f "train_ab.py" > /dev/null; then echo "REFUSING: a train_ab.py process is alive"; exit 3; fi
wsl_venv/bin/python -u bench_longrange.py > probe_dn80k_bench.out 2>&1
rc=$?
echo "bench exit=$rc"
if [ $rc -eq 0 ] && grep -q "结果已存" probe_dn80k_bench.out; then
  cp longrange_results.json v35_release/results/longrange_results_dn80k.json
  echo "archived -> v35_release/results/longrange_results_dn80k.json"
fi
echo "config-drift lines: $(grep -c 'CONFIG DRIFT' probe_dn80k_bench.out)"
grep -F "[load " probe_dn80k_bench.out
grep -F "结果已存" probe_dn80k_bench.out
tail -3 probe_dn80k_bench.out | grep -i -E "error|memory" | head -2
exit $rc
