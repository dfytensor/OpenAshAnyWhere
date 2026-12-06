#!/bin/bash
# chain_lc_ctrl2.sh — LC-C2 对照（非预注册诊断）：GDN@320k 用与 LC-C 相同的续训配方、窗长 384，但批保持预训练时的 bs16
#   （每步 6144 token；16278 步 = 100,012,032 token）。目的：把 LC-C 里 GDN 的 12% 提升拆成「每步 token 数翻倍」与
#   「优化器状态重置 / 学习率余弦到 3e-6」两部分。→ bench（GDN 的四个模型同场）→ 汇总（只打印，不做判读）。
cd /mnt/f/OpenASH2605
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OPENASH_CE_BF16_BWD=1
export OPENASH_TRITON_FUSE=1
ROOT=/mnt/e/OpenASH_loom
ST="$ROOT/lc_ctrl2_status.txt"
echo "lc-ctrl2 chain start $(date '+%F %T')" >> "$ST"
fail() { echo "lc-ctrl2 chain FAILED at $1 $(date '+%F %T')" >> "$ST"; exit 1; }

if pgrep -f "train_ab.py|train_gdn160k.py|train_sft.py|train_grpo" > /dev/null; then
  echo "lc-ctrl2: another training process is alive - refusing" >> "$ST"; fail 0-precondition
fi
if ! git -c core.autocrlf=true -c core.filemode=false diff --quiet --ignore-cr-at-eol HEAD -- '*.py' '*.sh' 2>/dev/null; then
  echo "lc-ctrl2: tracked source files differ from git HEAD - refusing to launch $(date '+%F %T')" >> "$ST"
  git -c core.autocrlf=true -c core.filemode=false diff --stat --ignore-cr-at-eol HEAD -- '*.py' '*.sh' >> "$ST" 2>/dev/null
  fail 0-source-drift
fi
echo "lc-ctrl2 source integrity gate passed (tracked .py/.sh content == HEAD $(git rev-parse --short HEAD)) $(date '+%F %T')" >> "$ST"
[ -f "$ROOT/full_gdn_320k/model.pt" ] || { echo "lc-ctrl2: missing parent weights" >> "$ST"; fail 0-precondition; }

STEPS=16278; BS=16; LEN=384; LR=3e-5; WARM=300; SEED=777
DATA_ABS=/mnt/f/OpenASH2605/minimind_data/pretrain_cached_1270238_384.pt
OUT="$ROOT/full_gdn_320k_tc384bs16"; LOG="$ROOT/full_gdn_320k_tc384bs16_wsl.log"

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
        echo "lc-ctrl2 STALL: $log silent for ${age}s at $(date '+%F %T') -> killing stage" >> "$ST"
        pkill -P "$pid" 2>/dev/null; kill "$pid" 2>/dev/null
        return 1
      fi
    else
      if [ $(( $(date +%s) - t_start )) -gt 2700 ]; then
        echo "lc-ctrl2 STALL: $log never created after 2700s at $(date '+%F %T') -> killing stage" >> "$ST"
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
  echo "lc-ctrl2 $name start $(date '+%F %T')" >> "$ST"
  "$@" > "$out" 2>&1 &
  local pid=$!
  local base=0; [ -f "$log" ] && base=$(stat -c %s "$log")
  watchdog "$log" "$pid" "$base" "$max" &
  local wpid=$!
  wait $pid; local rc=$?
  kill "$wpid" 2>/dev/null; wait "$wpid" 2>/dev/null
  echo "lc-ctrl2 $name exit=$rc $(date '+%F %T')" >> "$ST"
  return $rc
}

attempt=0
while [ $attempt -lt 3 ]; do
  attempt=$((attempt + 1))
  echo "lc-ctrl2 gdn-bs16 attempt $attempt start $(date '+%F %T')" >> "$ST"
  wsl_venv/bin/python -u train_gdn160k.py --init_from "$ROOT/full_gdn_320k/model.pt" \
      --seq_len $LEN --batch_size $BS --steps $STEPS --lr $LR --warmup $WARM \
      --eval_every 4000 --span_seed $SEED --data $DATA_ABS --out "$OUT" > "$LOG" 2>&1 &
  pid=$!
  watchdog "$LOG" "$pid" 0 1800 &
  wpid=$!
  wait $pid; rc=$?
  kill "$wpid" 2>/dev/null; wait "$wpid" 2>/dev/null
  echo "lc-ctrl2 gdn-bs16 attempt $attempt exit=$rc $(date '+%F %T')" >> "$ST"
  [ $rc -eq 0 ] && { echo "lc-ctrl2 gdn-bs16 done (attempt $attempt) $(date '+%F %T')" >> "$ST"; break; }
  rm -f "$OUT"/model*.pt          # 半成品不作数：下一次从头
  [ $attempt -ge 3 ] && fail A-gdn-bs16
  sleep 60
done

run_stage BENCH probe_lc_ctrl2_bench.run probe_lc_ctrl2_bench.out 900 bash run_lc_ctrl2_bench.sh || fail C-bench
run_stage SUMMARY compare_lc2.out compare_lc2.out 600 wsl_venv/bin/python -u compare_lc2.py || fail D-summary
echo "lc-ctrl2 chain DONE $(date '+%F %T')" >> "$ST"
