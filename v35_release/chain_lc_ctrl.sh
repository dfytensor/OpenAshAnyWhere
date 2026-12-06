#!/bin/bash
# chain_lc_ctrl.sh — LC-C 对照（非预注册诊断，只为解读 LC-1）：dmk@160k 与 GDN@320k 各用与 LC-1 完全相同的续训配方、
#   但窗长保持预训练时的 384（bs 32，每步同为 12288 token），各续训 8139 步 = 100,012,032 token。
#   目的：把 LC-1 里 GDN 的大幅提升拆成「长序列训练」与「续训配方本身（优化器重置、更多 token、每步 token 数变化）」两部分。
#   A. GDN 续训（窗长 384）→ B. dmk 续训（窗长 384）→ bench（两个对照 + LC-1 的两个模型 + 两个父模型）→ 2×2 汇总。
cd /mnt/f/OpenASH2605
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OPENASH_CE_BF16_BWD=1
export OPENASH_TRITON_FUSE=1
ROOT=/mnt/e/OpenASH_loom
ST="$ROOT/lc_ctrl_status.txt"
echo "lc-ctrl chain start $(date '+%F %T')" >> "$ST"
fail() { echo "lc-ctrl chain FAILED at $1 $(date '+%F %T')" >> "$ST"; exit 1; }

if pgrep -f "train_ab.py|train_gdn160k.py|train_sft.py|train_grpo" > /dev/null; then
  echo "lc-ctrl: another training process is alive - refusing" >> "$ST"; fail 0-precondition
fi
if ! git -c core.autocrlf=true -c core.filemode=false diff --quiet --ignore-cr-at-eol HEAD -- '*.py' '*.sh' 2>/dev/null; then
  echo "lc-ctrl: tracked source files differ from git HEAD - refusing to launch $(date '+%F %T')" >> "$ST"
  git -c core.autocrlf=true -c core.filemode=false diff --stat --ignore-cr-at-eol HEAD -- '*.py' '*.sh' >> "$ST" 2>/dev/null
  fail 0-source-drift
fi
echo "lc-ctrl source integrity gate passed (tracked .py/.sh content == HEAD $(git rev-parse --short HEAD)) $(date '+%F %T')" >> "$ST"
# 冒烟与代码都已在 LC-1 里验证过（HEAD 9ac7ebb 起未改训练代码）；这里只确认父模型权重文件在
for f in "$ROOT/full_v53dmk_160k/model.pt" "$ROOT/full_gdn_320k/model.pt"; do
  [ -f "$f" ] || { echo "lc-ctrl: missing $f" >> "$ST"; fail 0-precondition; }
done

STEPS=8139; BS=32; LEN=384; LR=3e-5; WARM=300; SEED=777
DATA_REL=minimind_data/pretrain_cached_1270238_384.pt
DATA_ABS=/mnt/f/OpenASH2605/minimind_data/pretrain_cached_1270238_384.pt
DMK_OUT="$ROOT/full_v53dmk_160k_tc384"; DMK_LOG="$ROOT/full_v53dmk_160k_tc384_wsl.log"
GDN_OUT="$ROOT/full_gdn_320k_tc384";   GDN_LOG="$ROOT/full_gdn_320k_tc384_wsl.log"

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
        echo "lc-ctrl STALL: $log silent for ${age}s at $(date '+%F %T') -> killing stage" >> "$ST"
        pkill -P "$pid" 2>/dev/null; kill "$pid" 2>/dev/null
        return 1
      fi
    else
      if [ $(( $(date +%s) - t_start )) -gt 2700 ]; then
        echo "lc-ctrl STALL: $log never created after 2700s at $(date '+%F %T') -> killing stage" >> "$ST"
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
  echo "lc-ctrl $name start $(date '+%F %T')" >> "$ST"
  "$@" > "$out" 2>&1 &
  local pid=$!
  local base=0; [ -f "$log" ] && base=$(stat -c %s "$log")
  watchdog "$log" "$pid" "$base" "$max" &
  local wpid=$!
  wait $pid; local rc=$?
  kill "$wpid" 2>/dev/null; wait "$wpid" 2>/dev/null
  echo "lc-ctrl $name exit=$rc $(date '+%F %T')" >> "$ST"
  return $rc
}

# ---- A. GDN@320k，窗长 384 的续训（先跑：它是最关键的对照，约 20 分钟）----
run_gdn() {
  local attempt=0
  while [ $attempt -lt 3 ]; do
    attempt=$((attempt + 1))
    echo "lc-ctrl gdn attempt $attempt start $(date '+%F %T')" >> "$ST"
    wsl_venv/bin/python -u train_gdn160k.py --init_from "$ROOT/full_gdn_320k/model.pt" \
        --seq_len $LEN --batch_size $BS --steps $STEPS --lr $LR --warmup $WARM \
        --eval_every 2000 --span_seed $SEED --data $DATA_ABS --out "$GDN_OUT" > "$GDN_LOG" 2>&1 &
    local pid=$!
    watchdog "$GDN_LOG" "$pid" 0 1800 &
    local wpid=$!
    wait $pid; local rc=$?
    kill "$wpid" 2>/dev/null; wait "$wpid" 2>/dev/null
    echo "lc-ctrl gdn attempt $attempt exit=$rc $(date '+%F %T')" >> "$ST"
    [ $rc -eq 0 ] && { echo "lc-ctrl gdn done (attempt $attempt) $(date '+%F %T')" >> "$ST"; return 0; }
    rm -f "$GDN_OUT"/model*.pt
    sleep 60
  done
  return 1
}
run_gdn || fail A-gdn

# ---- B. dmk@160k，窗长 384 的续训（可续跑，约 55 分钟）----
run_dmk() {
  local attempt=0
  while [ $attempt -lt 8 ]; do
    attempt=$((attempt + 1))
    local extra=()
    [ -f "$DMK_OUT/resume_latest.pt" ] && extra=(--resume_from "$DMK_OUT/resume_latest.pt")
    local base=0; [ -f "$DMK_LOG" ] && base=$(stat -c %s "$DMK_LOG")
    echo "lc-ctrl dmk attempt $attempt start $(date '+%F %T') resume=${extra[*]:-none}" >> "$ST"
    wsl_venv/bin/python -u train_ab.py --arch v53dmk --init_from "$ROOT/full_v53dmk_160k/model.pt" \
        --seq_len $LEN --batch_size $BS --steps $STEPS --lr $LR --warmup $WARM \
        --eval_every 2000 --resume_every 500 --span_seed $SEED --anchor_lambda 3e-6 \
        --data $DATA_REL --out "$DMK_OUT" "${extra[@]}" >> "$DMK_LOG" 2>&1 &
    local pid=$!
    watchdog "$DMK_LOG" "$pid" "$base" 1800 &
    local wpid=$!
    wait $pid; local rc=$?
    kill "$wpid" 2>/dev/null; wait "$wpid" 2>/dev/null
    echo "lc-ctrl dmk attempt $attempt exit=$rc $(date '+%F %T')" >> "$ST"
    [ $rc -eq 0 ] && { echo "lc-ctrl dmk done (attempt $attempt) $(date '+%F %T')" >> "$ST"; rm -f "$DMK_OUT/resume_latest.pt"; return 0; }
    sleep 60
  done
  return 1
}
run_dmk || fail B-dmk

# ---- C. bench：两个对照 + LC-1 的两个模型 + 两个父模型，同场 ----
run_stage BENCH probe_lc_ctrl_bench.run probe_lc_ctrl_bench.out 900 bash run_lc_ctrl_bench.sh || fail C-bench
# ---- D. 2×2 汇总（只打印与归档，不做判读：这是诊断，不是预注册实验）----
run_stage SUMMARY compare_lc.out compare_lc.out 600 wsl_venv/bin/python -u compare_lc.py || fail D-summary
echo "lc-ctrl chain DONE $(date '+%F %T')" >> "$ST"
