#!/bin/bash
# kill_chain_b.sh — 停掉 chain_scale4_b（其看门狗在启动阶段误杀），并在状态文件里如实记录原因
pkill -f "chain_scale4_b.sh"; pkill -f "run_scale_bench.sh"; pkill -f "train_ab.py --arch v53dms --steps 160000"
sleep 3
echo "scale4 note $(date '+%F %T'): the attempts above were killed instantly by a watchdog BUG - during startup the silence age was measured from the old log's mtime (last written at the 23:24 crash) instead of the attempt start; fixed: startup age now counts from the attempt start" >> /mnt/e/OpenASH_loom/scale4_status.txt
echo "remaining: $(pgrep -fa 'chain_scale4_b|train_ab.py|run_scale_bench' | grep -v pgrep | wc -l) procs | GPU: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"
