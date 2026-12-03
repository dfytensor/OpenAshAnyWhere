#!/bin/bash
# rerun_recall4_bench.sh — RECALL-4 链在 bench 阶段因 GDN@160k 权重损坏而失败；权重已从 11-26 备份恢复（CRC 通过），
#   这里只重跑 bench + 判读两个阶段（训练已完成，full_v53dsb_80k/model.pt 完好）
cd /mnt/f/OpenASH2605
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
ST=/mnt/e/OpenASH_loom/recall4_status.txt
fail() { echo "recall4 chain FAILED at $1 (rerun) $(date '+%F %T')" >> "$ST"; exit 1; }
if pgrep -f "train_ab.py|train_gdn160k.py" > /dev/null; then echo "recall4 rerun: a training process is alive - refusing" >> "$ST"; exit 3; fi
echo "recall4 rerun: GDN@160k restored from the 11-26 backup (CRC OK); bench + verdict again $(date '+%F %T')" >> "$ST"
export BENCH_KEYS="full_v53dsb_80k,full_v53dmk_80k,full_v53dms_80k,full_gdn_160k"
echo "recall4 BENCH (rerun) start $(date '+%F %T')" >> "$ST"
bash run_recall4_bench.sh > probe_recall4_bench.run 2>&1; rc=$?
echo "recall4 BENCH (rerun) exit=$rc $(date '+%F %T')" >> "$ST"
[ $rc -ne 0 ] && fail C-bench
echo "recall4 VERDICT start $(date '+%F %T')" >> "$ST"
wsl_venv/bin/python -u verdict_recall4.py > verdict_recall4.out 2>&1; rc=$?
echo "recall4 VERDICT exit=$rc $(date '+%F %T')" >> "$ST"
[ $rc -ne 0 ] && fail D-verdict
echo "recall4 chain DONE $(date '+%F %T')" >> "$ST"
cat probe_recall4_bench.run
echo "=== verdict ==="
cat verdict_recall4.out
