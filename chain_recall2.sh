#!/bin/bash
# chain_recall2.sh — RECALL-2 筛选：移位写入 dsk@80k → dmk@80k（各 80k 步 = 2 epochs）→ bench → 判读
#   预注册见 REPORT_v35.md「预注册：RECALL-2 筛选」。协议与 dms@80k 逐项相同（bs32、warmup 800、anchor 3e-6）。
#   每个变体：续训存档每 4000 步（写后 CRC 即验）、崩溃自动续训（≤8 次）、两段式看门狗、
#             40k 守门（只杀不捧：第 40000 步验证 ppl > 9.65 即终止该变体，不重启，进入下一个变体）。
#   链若因 WSL 被拆而消失，由 Windows 侧 recall2_supervise.sh 重新拉起（自动续训）。
cd /mnt/f/OpenASH2605
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
ROOT=/mnt/e/OpenASH_loom
ST="$ROOT/recall2_status.txt"
echo "recall2 chain start $(date '+%F %T')" >> "$ST"
fail() { echo "recall2 chain FAILED at $1 $(date '+%F %T')" >> "$ST"; exit 1; }

gpu_ok() {
  wsl_venv/bin/python -c "import torch; x = torch.ones(64, 64, device='cuda'); assert float((x @ x).sum().item()) == 262144.0" > /dev/null 2>&1
}

watchdog() {   # $1 日志  $2 阶段进程 pid  $3 本次尝试开始时的日志字节数  $4 运行中静默阈值秒
  local log="$1" pid="$2" base="${3:-0}" max_run="${4:-1800}"
  local t_start; t_start=$(date +%s)
  while kill -0 "$pid" 2>/dev/null; do
    if [ -f "$log" ]; then
      local size mt max age
      size=$(stat -c %s "$log"); mt=$(stat -c %Y "$log")
      if [ "$size" -gt "$base" ]; then
        max=$max_run; age=$(( $(date +%s) - mt ))
      else
        max=2700; age=$(( $(date +%s) - ( mt > t_start ? mt : t_start ) ))
      fi
      if [ $age -gt $max ]; then
        echo "recall2 STALL: $log silent for ${age}s at $(date '+%F %T') -> killing stage" >> "$ST"
        pkill -P "$pid" 2>/dev/null; kill "$pid" 2>/dev/null
        return 1
      fi
    else
      if [ $(( $(date +%s) - t_start )) -gt 2700 ]; then
        echo "recall2 STALL: $log never created after 2700s at $(date '+%F %T') -> killing stage" >> "$ST"
        pkill -P "$pid" 2>/dev/null; kill "$pid" 2>/dev/null
        return 1
      fi
    fi
    sleep 60
  done
  return 0
}

run_stage() {  # $1 名称  $2 标准输出日志  $3 被监视日志  $4 运行中静默阈值秒  $5... 命令
  local name="$1" out="$2" log="$3" max="$4"; shift 4
  echo "recall2 $name start $(date '+%F %T')" >> "$ST"
  "$@" > "$out" 2>&1 &
  local pid=$!
  local base=0; [ -f "$log" ] && base=$(stat -c %s "$log")
  watchdog "$log" "$pid" "$base" "$max" &
  local wpid=$!
  wait $pid; local rc=$?
  kill "$wpid" 2>/dev/null; wait "$wpid" 2>/dev/null
  echo "recall2 $name exit=$rc $(date '+%F %T')" >> "$ST"
  return $rc
}

# 40k 守门：日志出现第 40000 步的验证值后，ppl > 9.65 即终止该变体（dms@80k 同步数 9.37 的 +3%）
gate40() {   # $1 名称  $2 训练进程 pid  $3 日志  $4 输出目录
  local name="$1" pid="$2" log="$3" out="$4"
  while kill -0 "$pid" 2>/dev/null; do
    if grep -q -E "step +40000 \|" "$log" 2>/dev/null; then
      local ppl
      ppl=$(grep -A1 -E "step +40000 \|" "$log" | grep -E ">> val" | tail -1 | sed -E 's/.*ppl ([0-9.]+).*/\1/')
      if [ -n "$ppl" ]; then
        if awk -v p="$ppl" 'BEGIN { exit !(p > 9.65) }'; then
          echo "recall2 $name KILLED at the 40k gate: val ppl $ppl > 9.65 $(date '+%F %T')" >> "$ST"
          touch "$out/KILLED_40k"
          pkill -P "$pid" 2>/dev/null; kill "$pid" 2>/dev/null
        else
          echo "recall2 $name passed the 40k gate: val ppl $ppl (line 9.65) $(date '+%F %T')" >> "$ST"
        fi
        break
      fi
    fi
    sleep 60
  done
}

train_variant() {   # $1 名称  $2 arch  返回 0=完成 3=被守门终止 1=失败
  local name="$1" arch="$2"
  local out="$ROOT/full_${arch}_80k" log="$ROOT/full_${arch}_80k_wsl.log"
  local attempt=0
  while [ $attempt -lt 8 ]; do
    attempt=$((attempt + 1))
    if [ -f "$out/KILLED_40k" ]; then
      echo "recall2 $name: 40k-gate kill marker present - not restarting $(date '+%F %T')" >> "$ST"
      return 3
    fi
    local extra=()
    [ -f "$out/resume_latest.pt" ] && extra=(--resume_from "$out/resume_latest.pt")
    local n=0
    until gpu_ok; do
      n=$((n + 1))
      [ $n -ge 10 ] && { echo "recall2 $name: CUDA stack unusable after 10 checks $(date '+%F %T')" >> "$ST"; return 1; }
      echo "recall2 $name: CUDA sanity check failed, waiting 120 s (check $n) $(date '+%F %T')" >> "$ST"
      sleep 120
    done
    local base=0; [ -f "$log" ] && base=$(stat -c %s "$log")
    echo "recall2 $name attempt $attempt start $(date '+%F %T') resume=${extra[*]:-none}" >> "$ST"
    wsl_venv/bin/python -u train_ab.py --arch "$arch" --steps 80000 --warmup 800 --eval_every 8000 \
        --resume_every 4000 --anchor_lambda 3e-6 --seq_len 384 --batch_size 32 \
        --data minimind_data/pretrain_cached_1270238_384.pt --out "$out" "${extra[@]}" >> "$log" 2>&1 &
    local pid=$!
    watchdog "$log" "$pid" "$base" 1800 &
    local wpid=$!
    gate40 "$name" "$pid" "$log" "$out" &
    local gpid=$!
    wait $pid; local rc=$?
    kill "$wpid" 2>/dev/null; wait "$wpid" 2>/dev/null
    wait "$gpid" 2>/dev/null
    local last
    last=$(grep -E "step +[0-9]+ \|" "$log" | tail -1 | awk '{print $3}')
    echo "recall2 $name attempt $attempt exit=$rc last_step=${last:-none} $(date '+%F %T')" >> "$ST"
    if [ $rc -eq 0 ]; then
      echo "recall2 $name done (attempt $attempt) $(date '+%F %T')" >> "$ST"
      return 0
    fi
    if [ -f "$out/KILLED_40k" ]; then
      echo "recall2 $name stopped by the 40k gate $(date '+%F %T')" >> "$ST"
      return 3
    fi
    sleep 90
  done
  return 1
}

train_variant dsk v53dsk; rc_sk=$?
echo "recall2 dsk result rc=$rc_sk (0 done / 3 killed at 40k / 1 failed) $(date '+%F %T')" >> "$ST"
[ $rc_sk -eq 1 ] && fail A-dsk
train_variant dmk v53dmk; rc_mk=$?
echo "recall2 dmk result rc=$rc_mk (0 done / 3 killed at 40k / 1 failed) $(date '+%F %T')" >> "$ST"
[ $rc_mk -eq 1 ] && fail B-dmk

# bench 只纳入跑完的变体（被 40k 守门终止的变体没有 model.pt）
BK=""
[ $rc_sk -eq 0 ] && BK="$BK,full_v53dsk_80k"
[ $rc_mk -eq 0 ] && BK="$BK,full_v53dmk_80k"
export BENCH_KEYS="${BK#,},full_v53dms_80k,full_gdn_160k"
echo "recall2 bench BENCH_KEYS=$BENCH_KEYS" >> "$ST"
run_stage BENCH probe_recall2_bench.run probe_recall2_bench.out 900 bash run_recall2_bench.sh || fail C-bench
run_stage VERDICT verdict_recall2.out verdict_recall2.out 600 wsl_venv/bin/python -u verdict_recall2.py || fail D-verdict
echo "recall2 chain DONE $(date '+%F %T')" >> "$ST"
