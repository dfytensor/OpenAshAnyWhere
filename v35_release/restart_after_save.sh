#!/bin/bash
# restart_after_save.sh — 等到第 8000 步的续训档落盘后，重启训练进程（链会自动从该档续训，attempt 2）
#   目的：03:09 停掉失控冒烟进程后，训练步速从 473 升到 800 再缓慢回落到 610（GPU 时钟/功率/温度均正常）；
#   用重启区分"进程内部状态"与"外部环境"。续训档位级等价已实测，协议不受影响。
cd /mnt/f/OpenASH2605
LOG=/mnt/e/OpenASH_loom/full_v53dmk_160k_wsl.log
ST=/mnt/e/OpenASH_loom/recall3_status.txt
n=0
until grep -q "resume state saved (step 8000)" "$LOG"; do
  n=$((n + 1)); [ $n -ge 90 ] && { echo "TIMEOUT waiting for the step-8000 save"; exit 1; }
  sleep 10
done
echo "step-8000 resume state on disk at $(date '+%F %T')"
ls -la /mnt/e/OpenASH_loom/full_v53dmk_160k/ | tail -6
pid=$(pgrep -f "python -u train_ab.py --arch v53dmk" | head -1)
echo "killing training pid $pid at $(date '+%F %T')"
kill "$pid"
sleep 8
pgrep -fa "train_ab.py" | grep -v pgrep || echo "(training process gone; the chain will resume from step 8000 after its 90 s pause)"
echo "restart_after_save done $(date '+%F %T')" >> "$ST"
