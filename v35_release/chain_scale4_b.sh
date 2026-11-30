#!/bin/bash
# chain_scale4_b.sh — SCALE-终局 B–F 阶段（A 阶段 GDN 已于 2026-11-29 21:59:52 完成，终值 7.85）
#   2026-11-29 23:24 首次 B 阶段在第 ~8900 步因 "CUDA error: unknown error" 崩溃，无中途存档，全部丢失。
#   本版改动：
#     - 训练每 4000 步原子写入完整续训状态（resume_latest.pt）；崩溃后自动从最近存档续训，最多 8 次
#     - 每次尝试前用小算子确认 CUDA 栈可用，不可用则每 2 分钟重试
#     - 看门狗分两段：启动阶段（日志自本次尝试开始未增长）45 分钟；训练中 30 分钟
#   续训与不中断运行的等价性由 test_resume.sh 实测通过后方可使用本链。
cd /mnt/f/OpenASH2605
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
ROOT=/mnt/e/OpenASH_loom
ST="$ROOT/scale4_status.txt"
OUT="$ROOT/full_v53dms_160k"
LOG="$ROOT/full_v53dms_160k_wsl.log"
echo "scale4-B chain start $(date '+%F %T') - rerun of stages B-F with resumable training (after the 23:24 crash)" >> "$ST"
fail() { echo "scale4-B chain FAILED at $1 $(date '+%F %T')" >> "$ST"; exit 1; }

gpu_ok() {
  wsl_venv/bin/python -c "import torch; x = torch.ones(64, 64, device='cuda'); assert float((x @ x).sum().item()) == 262144.0" > /dev/null 2>&1
}

watchdog() {   # $1 日志  $2 阶段进程 pid  $3 本次尝试开始时的日志字节数  $4 运行中静默阈值秒
  local log="$1" pid="$2" base="${3:-0}" max_run="${4:-1800}"
  local t_start; t_start=$(date +%s)
  while kill -0 "$pid" 2>/dev/null; do
    if [ -f "$log" ]; then
      # 启动阶段（日志自本次尝试开始未增长）：从"本次尝试开始"起计时，阈值 45 分钟；
      #   不能从日志的旧 mtime 起算——重试时旧 mtime 可能已是几十分钟前（2026-11-30 00:13 的误杀即此原因）。
      # 运行阶段：从日志的最近写入起计时，阈值 max_run。
      local size mt max age
      size=$(stat -c %s "$log"); mt=$(stat -c %Y "$log")
      if [ "$size" -gt "$base" ]; then
        max=$max_run; age=$(( $(date +%s) - mt ))
      else
        max=2700; age=$(( $(date +%s) - ( mt > t_start ? mt : t_start ) ))
      fi
      [ -n "$WATCHDOG_DEBUG" ] && echo "watchdog: size=$size base=$base age=$age max=$max"
      if [ $age -gt $max ]; then
        echo "scale4 STALL: $log silent for ${age}s at $(date '+%F %T') -> killing stage" >> "$ST"
        pkill -P "$pid" 2>/dev/null; kill "$pid" 2>/dev/null
        return 1
      fi
    else
      # 日志还不存在：只从本次尝试开始计时（45 分钟）
      if [ $(( $(date +%s) - t_start )) -gt 2700 ]; then
        echo "scale4 STALL: $log never created after 2700s at $(date '+%F %T') -> killing stage" >> "$ST"
        pkill -P "$pid" 2>/dev/null; kill "$pid" 2>/dev/null
        return 1
      fi
    fi
    sleep 60
  done
  return 0
}

run_stage() {  # $1 名称  $2 标准输出日志  $3 被监视日志  $4 静默阈值秒  $5... 命令
  local name="$1" out="$2" log="$3" max="$4"; shift 4
  echo "scale4 $name start $(date '+%F %T')" >> "$ST"
  "$@" > "$out" 2>&1 &
  local pid=$!
  local base=0; [ -f "$log" ] && base=$(stat -c %s "$log")
  watchdog "$log" "$pid" "$base" "$max" &
  local wpid=$!
  wait $pid; local rc=$?
  kill "$wpid" 2>/dev/null; wait "$wpid" 2>/dev/null
  echo "scale4 $name exit=$rc $(date '+%F %T')" >> "$ST"
  return $rc
}

# ---------- B. dms 160k（bs32 × 160k = 1.966B tokens；旗舰真实配方），带自动续训 ----------
train_dms() {
  local attempt=0
  while [ $attempt -lt 8 ]; do
    attempt=$((attempt + 1))
    local extra=()
    [ -f "$OUT/resume_latest.pt" ] && extra=(--resume_from "$OUT/resume_latest.pt")
    local n=0
    until gpu_ok; do
      n=$((n + 1))
      [ $n -ge 10 ] && { echo "scale4 DMS: CUDA stack unusable after 10 checks $(date '+%F %T')" >> "$ST"; return 2; }
      echo "scale4 DMS: CUDA sanity check failed, waiting 120 s (check $n) $(date '+%F %T')" >> "$ST"
      sleep 120
    done
    local base=0; [ -f "$LOG" ] && base=$(stat -c %s "$LOG")
    echo "scale4 DMS attempt $attempt start $(date '+%F %T') resume=${extra[*]:-none}" >> "$ST"
    wsl_venv/bin/python -u train_ab.py --arch v53dms --steps 160000 --warmup 800 --eval_every 8000 \
        --save_every 40000 --resume_every 4000 --anchor_lambda 3e-6 --seq_len 384 --batch_size 32 \
        --data minimind_data/pretrain_cached_1270238_384.pt --out "$OUT" "${extra[@]}" >> "$LOG" 2>&1 &
    local pid=$!
    watchdog "$LOG" "$pid" "$base" 1800 &
    local wpid=$!
    wait $pid; local rc=$?
    kill "$wpid" 2>/dev/null; wait "$wpid" 2>/dev/null
    local last
    last=$(grep -E "step +[0-9]+ \|" "$LOG" | tail -1 | awk '{print $3}')
    echo "scale4 DMS attempt $attempt exit=$rc last_step=${last:-none} $(date '+%F %T')" >> "$ST"
    if [ $rc -eq 0 ]; then
      echo "scale4 DMS done (attempt $attempt) $(date '+%F %T')" >> "$ST"
      return 0
    fi
    sleep 90
  done
  return 1
}
train_dms || fail B-DMS

# ---------- C. 3 epoch 中途点整理成 bench 可读的目录 ----------
mkdir -p "$ROOT/full_gdn_240k" "$ROOT/full_v53dms_120k"
cp "$ROOT/full_gdn_320k/model_step240000.pt" "$ROOT/full_gdn_240k/model.pt" || fail C-copy-gdn
cp "$OUT/model_step120000.pt" "$ROOT/full_v53dms_120k/model.pt" || fail C-copy-dms
echo "scale4 C interim checkpoints prepared $(date '+%F %T')" >> "$ST"

# ---------- D. 官方 bench（四个模型同场） ----------
run_stage BENCH probe_scale_bench.run probe_scale_bench.out 900 bash run_scale_bench.sh || fail D-bench

# ---------- E. 判读 ----------
run_stage VERDICT verdict_scale.out verdict_scale.out 600 wsl_venv/bin/python -u verdict_scale.py || fail E-verdict

# ---------- F. 解码一致性 + O(1)（dms@160k） ----------
run_stage DECODE test_dms160k_decode.run test_dms160k_decode.out 900 \
    env DECODE_MODELS="dms@160k:v53dms:$OUT/model.pt" bash run_test_loom_decode.sh test_dms160k_decode.out || fail F-decode

echo "scale4-B chain DONE $(date '+%F %T')" >> "$ST"
