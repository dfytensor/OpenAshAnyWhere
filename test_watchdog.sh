#!/bin/bash
# test_watchdog.sh — 把 chain_scale4_b.sh 里的 watchdog 函数单独拿出来做模拟测试（不启动任何训练）
#   场景 1：日志很旧（1 小时前）、本次尝试开始后日志未增长 → 启动阶段，应从尝试开始计时，70 秒内不得杀
#   场景 2：日志在尝试开始后增长过、之后静默，max_run=20 → 运行阶段，应在一到两次检查内杀掉
#   场景 3：日志文件不存在 → 只从尝试开始计时，70 秒内不得杀
cd /mnt/f/OpenASH2605
W=/tmp/wd_test; rm -rf $W; mkdir -p $W
sed -n '/^watchdog() {/,/^}/p' chain_scale4_b.sh > $W/wd.sh
echo "extracted watchdog lines: $(grep -c . $W/wd.sh)"
ST=$W/status.txt; : > $ST
export WATCHDOG_DEBUG=1
source $W/wd.sh
LOG=$W/train.log
echo old > $LOG; touch -d '1 hour ago' $LOG
base=$(stat -c %s $LOG)
echo "--- scenario 1: old log (mtime 1h ago), no growth, max_run=1800 -> must survive 70 s ---"
sleep 100 & pid=$!
watchdog "$LOG" "$pid" "$base" 1800 2>&1 & wd=$!
sleep 70
if kill -0 $pid 2>/dev/null; then echo "scenario 1: PASS (alive after 70 s)"; else echo "scenario 1: FAIL (killed)"; fi
kill $pid $wd 2>/dev/null; wait 2>/dev/null
echo "status file: [$(cat $ST)]"
echo "--- scenario 2: log grows at t=3s then silent, max_run=20 -> must be killed within ~20-80 s ---"
: > $ST
sleep 300 & pid=$!
watchdog "$LOG" "$pid" "$base" 20 2>&1 & wd=$!
sleep 3; echo new >> $LOG; touch $LOG
t0=$(date +%s)
while kill -0 $pid 2>/dev/null; do sleep 5; [ $(( $(date +%s) - t0 )) -gt 150 ] && break; done
if kill -0 $pid 2>/dev/null; then echo "scenario 2: FAIL (still alive after 150 s)"; kill $pid $wd 2>/dev/null; else echo "scenario 2: PASS (killed $(( $(date +%s) - t0 )) s after the last write; expected about 55)"; fi
wait 2>/dev/null
echo "status file: [$(cat $ST)]"
echo "--- scenario 3: log does not exist -> must survive 70 s ---"
: > $ST
LOG2=$W/none.log
sleep 100 & pid=$!
watchdog "$LOG2" "$pid" 0 1800 2>&1 & wd=$!
sleep 70
if kill -0 $pid 2>/dev/null; then echo "scenario 3: PASS (alive after 70 s)"; else echo "scenario 3: FAIL (killed)"; fi
kill $pid $wd 2>/dev/null; wait 2>/dev/null
echo "status file: [$(cat $ST)]"
echo "watchdog test finished"
