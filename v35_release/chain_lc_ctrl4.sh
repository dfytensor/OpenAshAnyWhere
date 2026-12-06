#!/bin/bash
# chain_lc_ctrl4.sh — LC-C4 对照（非预注册诊断）：dmk@160k 与 GDN@320k 各用与 LC-C 相同的续训配方、窗长 384，
#   每步 token 数再加倍到 49152（dmk：bs32 × 梯度累积 4；GDN：bs64 × 梯度累积 2），各 2035 步 = 100,024,320 token。
#   目的：LC-C3 里 dmk 对 GDN 的差距随批变大在收窄（都 12288 时 9.5%–13.6%，都 24576 时 7.2%–11.5%），再看一倍。
#   A. GDN（先跑，约 17 分钟）→ B. dmk（可续跑，约 50 分钟）→ bench（六个模型同场）→ 汇总（只打印）。
cd /mnt/f/OpenASH2605
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OPENASH_CE_BF16_BWD=1
export OPENASH_TRITON_FUSE=1
ROOT=/mnt/e/OpenASH_loom
ST="$ROOT/lc_ctrl4_status.txt"
echo "lc-ctrl4 chain start $(date '+%F %T')" >> "$ST"
fail() { echo "lc-ctrl4 chain FAILED at $1 $(date '+%F %T')" >> "$ST"; exit 1; }

if pgrep -f "train_ab.py|train_gdn160k.py|train_sft.py|train_grpo" > /dev/null; then
  echo "lc-ctrl4: another training process is alive - refusing" >> "$ST"; fail 0-precondition
fi
if ! git -c core.autocrlf=true -c core.filemode=false diff --quiet --ignore-cr-at-eol HEAD -- '*.py' '*.sh' 2>/dev/null; then
  echo "lc-ctrl4: tracked source files differ from git HEAD - refusing to launch $(date '+%F %T')" >> "$ST"
  git -c core.autocrlf=true -c core.filemode=false diff --stat --ignore-cr-at-eol HEAD -- '*.py' '*.sh' >> "$ST" 2>/dev/null
  fail 0-source-drift
fi
echo "lc-ctrl4 source integrity gate passed (tracked .py/.sh content == HEAD $(git rev-parse --short HEAD)) $(date '+%F %T')" >> "$ST"
for f in "$ROOT/full_v53dmk_160k/model.pt" "$ROOT/full_gdn_320k/model.pt"; do
  [ -f "$f" ] || { echo "lc-ctrl4: missing $f" >> "$ST"; fail 0-precondition; }
done

STEPS=2035; LEN=384; LR=3e-5; WARM=300; SEED=777
DATA_REL=minimind_data/pretrain_cached_1270238_384.pt
DATA_ABS=/mnt/f/OpenASH2605/minimind_data/pretrain_cached_1270238_384.pt
DMK_OUT="$ROOT/full_v53dmk_160k_tc384bs128"; DMK_LOG="$ROOT/full_v53dmk_160k_tc384bs128_wsl.log"
GDN_OUT="$ROOT/full_gdn_320k_tc384bs128";   GDN_LOG="$ROOT/full_gdn_320k_tc384bs128_wsl.log"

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
        echo "lc-ctrl4 STALL: $log silent for ${age}s at $(date '+%F %T') -> killing stage" >> "$ST"
        pkill -P "$pid" 2>/dev/null; kill "$pid" 2>/dev/null
        return 1
      fi
    else
      if [ $(( $(date +%s) - t_start )) -gt 2700 ]; then
        echo "lc-ctrl4 STALL: $log never created after 2700s at $(date '+%F %T') -> killing stage" >> "$ST"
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
  echo "lc-ctrl4 $name start $(date '+%F %T')" >> "$ST"
  "$@" > "$out" 2>&1 &
  local pid=$!
  local base=0; [ -f "$log" ] && base=$(stat -c %s "$log")
  watchdog "$log" "$pid" "$base" "$max" &
  local wpid=$!
  wait $pid; local rc=$?
  kill "$wpid" 2>/dev/null; wait "$wpid" 2>/dev/null
  echo "lc-ctrl4 $name exit=$rc $(date '+%F %T')" >> "$ST"
  return $rc
}

# ---- A. GDN：bs64 × 累积 2（每步 49152 token）----
attempt=0
while [ $attempt -lt 3 ]; do
  attempt=$((attempt + 1))
  echo "lc-ctrl4 gdn-49152 attempt $attempt start $(date '+%F %T')" >> "$ST"
  wsl_venv/bin/python -u train_gdn160k.py --init_from "$ROOT/full_gdn_320k/model.pt" \
      --seq_len $LEN --batch_size 64 --accum 2 --steps $STEPS --lr $LR --warmup $WARM \
      --eval_every 500 --span_seed $SEED --data $DATA_ABS --out "$GDN_OUT" > "$GDN_LOG" 2>&1 &
  pid=$!
  watchdog "$GDN_LOG" "$pid" 0 1800 &
  wpid=$!
  wait $pid; rc=$?
  kill "$wpid" 2>/dev/null; wait "$wpid" 2>/dev/null
  echo "lc-ctrl4 gdn-49152 attempt $attempt exit=$rc $(date '+%F %T')" >> "$ST"
  [ $rc -eq 0 ] && { echo "lc-ctrl4 gdn-49152 done (attempt $attempt) $(date '+%F %T')" >> "$ST"; break; }
  rm -f "$GDN_OUT"/model*.pt
  [ $attempt -ge 3 ] && fail A-gdn
  sleep 60
done

# ---- B. dmk：bs32 × 累积 4（每步 49152 token；可续跑）----
attempt=0
while [ $attempt -lt 8 ]; do
  attempt=$((attempt + 1))
  extra=()
  [ -f "$DMK_OUT/resume_latest.pt" ] && extra=(--resume_from "$DMK_OUT/resume_latest.pt")
  base=0; [ -f "$DMK_LOG" ] && base=$(stat -c %s "$DMK_LOG")
  n=0
  until gpu_ok; do
    n=$((n + 1))
    [ $n -ge 10 ] && { echo "lc-ctrl4 dmk: CUDA stack unusable after 10 checks $(date '+%F %T')" >> "$ST"; fail B-dmk; }
    echo "lc-ctrl4 dmk: CUDA sanity check failed, waiting 120 s (check $n) $(date '+%F %T')" >> "$ST"
    sleep 120
  done
  echo "lc-ctrl4 dmk-49152 attempt $attempt start $(date '+%F %T') resume=${extra[*]:-none}" >> "$ST"
  wsl_venv/bin/python -u train_ab.py --arch v53dmk --init_from "$ROOT/full_v53dmk_160k/model.pt" \
      --seq_len $LEN --batch_size 32 --accum 4 --steps $STEPS --lr $LR --warmup $WARM \
      --eval_every 500 --resume_every 250 --span_seed $SEED --anchor_lambda 3e-6 \
      --data $DATA_REL --out "$DMK_OUT" "${extra[@]}" >> "$DMK_LOG" 2>&1 &
  pid=$!
  watchdog "$DMK_LOG" "$pid" "$base" 1800 &
  wpid=$!
  wait $pid; rc=$?
  kill "$wpid" 2>/dev/null; wait "$wpid" 2>/dev/null
  echo "lc-ctrl4 dmk-49152 attempt $attempt exit=$rc $(date '+%F %T')" >> "$ST"
  [ $rc -eq 0 ] && { echo "lc-ctrl4 dmk-49152 done (attempt $attempt) $(date '+%F %T')" >> "$ST"; rm -f "$DMK_OUT/resume_latest.pt"; break; }
  [ $attempt -ge 8 ] && fail B-dmk
  sleep 60
done

# ---- C. bench：两个 49152 模型 + 两个 24576 模型 + 两个父模型，同场 ----
run_stage BENCH probe_lc_ctrl4_bench.run probe_lc_ctrl4_bench.out 900 bash run_lc_ctrl4_bench.sh || fail C-bench
# ---- D. 汇总（并入此前各档的结果；只打印与归档，不做判读）----
run_stage SUMMARY compare_lc4.out compare_lc4.out 600 wsl_venv/bin/python -u compare_lc4.py || fail D-summary
echo "lc-ctrl4 chain DONE $(date '+%F %T')" >> "$ST"
