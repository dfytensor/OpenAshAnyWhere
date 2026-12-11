#!/bin/bash
# finish_dys.sh — dyR 的链在 B-pos2048 失败（probe_pos2048.py 自己的 ARCH_OF 映射表里没有 full_v53dy_s2_80k；训练与 bench 都已完成）。
#   映射表补上之后，用链里原来的命令把剩下的两步跑完：L=2048 逐位置探针（含归档）→ 判读。命令与环境变量与 chain_dys.sh 逐字相同。
#   本脚本自己不判通过：探针或判读失败就写 FAILED。GPU 上有训练 / 链进程时拒绝运行。
cd /mnt/f/OpenASH2605
if pgrep -f "[t]rain_ab.py|[t]rain_gdn160k.py|[b]ash chain_" > /dev/null; then echo "REFUSING: a training/chain process is alive"; exit 3; fi
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
ROOT=/mnt/e/OpenASH_loom
ST="$ROOT/dys_status.txt"
export BENCH_KEYS="full_v53dy_s2_80k,full_v53dy_80k,full_gdn_bs32_160k,full_v53dmn_80k"
echo "dys manual continuation start (after fixing the ARCH_OF mapping in probe_pos2048.py) $(date '+%F %T')" >> "$ST"
echo "dys POS2048 (manual) start $(date '+%F %T')" >> "$ST"
wsl_venv/bin/python -u probe_pos2048.py > probe_pos2048.run 2>&1
rc=$?
echo "dys POS2048 (manual) exit=$rc $(date '+%F %T')" >> "$ST"
if [ $rc -ne 0 ]; then echo "dys chain FAILED at B-pos2048 (manual rerun) $(date '+%F %T')" >> "$ST"; tail -n 12 probe_pos2048.run; exit 1; fi
cp pos2048_results.json v35_release/results/pos2048_dys.json && echo "dys pos2048 archived $(date '+%F %T')" >> "$ST"
echo "dys VERDICT start $(date '+%F %T')" >> "$ST"
wsl_venv/bin/python -u verdict_dys.py > verdict_dys.out 2>&1
rc=$?
echo "dys VERDICT exit=$rc $(date '+%F %T')" >> "$ST"
if [ $rc -ne 0 ]; then echo "dys chain FAILED at C-verdict $(date '+%F %T')" >> "$ST"; tail -n 12 verdict_dys.out; exit 1; fi
echo "dys chain DONE (training, bench and verdict complete; POS2048 and VERDICT run by finish_dys.sh) $(date '+%F %T')" >> "$ST"
tail -n 8 "$ST"
exit 0
