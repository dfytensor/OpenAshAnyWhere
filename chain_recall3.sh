#!/bin/bash
# chain_recall3.sh — RECALL-3 终局：主记忆 MEM 头移位写入 dmk@160k（4 epoch，等 token 对 GDN@320k）
#   判据见 REPORT_v35.md「预注册：RECALL-2 筛选」第 3 条（2026-12-02 发射前写死），由 verdict_recall3.py 机械执行。
#   训练（带续训 + 自动重启 + 两段式看门狗）→ 3 epoch 中途点整理 → bench（六模型同场）→ 判读 → 解码一致性测试
#   协议与 dms@160k / dms8@160k 逐项相同（bs32、warmup 800、anchor 3e-6、160k 步、同数据同种子）。
cd /mnt/f/OpenASH2605
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
ROOT=/mnt/e/OpenASH_loom
ST="$ROOT/recall3_status.txt"
OUT="$ROOT/full_v53dmk_160k"
LOG="$ROOT/full_v53dmk_160k_wsl.log"
echo "recall3 chain start $(date '+%F %T')" >> "$ST"     # 追加：重新拉起时不抹掉历史（WSL 故障后由监督进程重启）
fail() { echo "recall3 chain FAILED at $1 $(date '+%F %T')" >> "$ST"; exit 1; }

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
      [ -n "$WATCHDOG_DEBUG" ] && echo "watchdog: size=$size base=$base age=$age max=$max"
      if [ $age -gt $max ]; then
        echo "recall3 STALL: $log silent for ${age}s at $(date '+%F %T') -> killing stage" >> "$ST"
        pkill -P "$pid" 2>/dev/null; kill "$pid" 2>/dev/null
        return 1
      fi
    else
      if [ $(( $(date +%s) - t_start )) -gt 2700 ]; then
        echo "recall3 STALL: $log never created after 2700s at $(date '+%F %T') -> killing stage" >> "$ST"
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
  echo "recall3 $name start $(date '+%F %T')" >> "$ST"
  "$@" > "$out" 2>&1 &
  local pid=$!
  local base=0; [ -f "$log" ] && base=$(stat -c %s "$log")
  watchdog "$log" "$pid" "$base" "$max" &
  local wpid=$!
  wait $pid; local rc=$?
  kill "$wpid" 2>/dev/null; wait "$wpid" 2>/dev/null
  echo "recall3 $name exit=$rc $(date '+%F %T')" >> "$ST"
  return $rc
}

train_dmk() {
  local attempt=0
  while [ $attempt -lt 8 ]; do
    attempt=$((attempt + 1))
    local extra=()
    [ -f "$OUT/resume_latest.pt" ] && extra=(--resume_from "$OUT/resume_latest.pt")
    local n=0
    until gpu_ok; do
      n=$((n + 1))
      [ $n -ge 10 ] && { echo "recall3: CUDA stack unusable after 10 checks $(date '+%F %T')" >> "$ST"; return 2; }
      echo "recall3: CUDA sanity check failed, waiting 120 s (check $n) $(date '+%F %T')" >> "$ST"
      sleep 120
    done
    local base=0; [ -f "$LOG" ] && base=$(stat -c %s "$LOG")
    echo "recall3 train attempt $attempt start $(date '+%F %T') resume=${extra[*]:-none}" >> "$ST"
    wsl_venv/bin/python -u train_ab.py --arch v53dmk --steps 160000 --warmup 800 --eval_every 8000 \
        --save_every 40000 --resume_every 4000 --anchor_lambda 3e-6 --seq_len 384 --batch_size 32 \
        --data minimind_data/pretrain_cached_1270238_384.pt --out "$OUT" "${extra[@]}" >> "$LOG" 2>&1 &
    local pid=$!
    watchdog "$LOG" "$pid" "$base" 1800 &
    local wpid=$!
    wait $pid; local rc=$?
    kill "$wpid" 2>/dev/null; wait "$wpid" 2>/dev/null
    local last
    last=$(grep -E "step +[0-9]+ \|" "$LOG" | tail -1 | awk '{print $3}')
    echo "recall3 train attempt $attempt exit=$rc last_step=${last:-none} $(date '+%F %T')" >> "$ST"
    if [ $rc -eq 0 ]; then
      echo "recall3 train done (attempt $attempt) $(date '+%F %T')" >> "$ST"
      return 0
    fi
    sleep 90
  done
  return 1
}
train_dmk || fail A-train

mkdir -p "$ROOT/full_v53dmk_120k"
cp "$OUT/model_step120000.pt" "$ROOT/full_v53dmk_120k/model.pt" || fail B-copy
echo "recall3 interim checkpoint prepared $(date '+%F %T')" >> "$ST"

run_stage BENCH probe_recall3_bench.run probe_recall3_bench.out 900 bash run_recall3_bench.sh || fail C-bench
run_stage VERDICT verdict_recall3.out verdict_recall3.out 600 wsl_venv/bin/python -u verdict_recall3.py || fail D-verdict
# 解码一致性（预注册的已知限制：移位变体的 O(1) 解码路径须在终局前补齐；未补齐则本阶段如实失败，不影响上方判读）
run_stage DECODE test_dmk_decode.run test_dmk_decode.out 900 \
    env DECODE_MODELS="dmk@160k:v53dmk:$OUT/model.pt" bash run_test_loom_decode.sh test_dmk_decode.out || fail E-decode
echo "recall3 chain DONE $(date '+%F %T')" >> "$ST"
