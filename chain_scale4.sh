#!/bin/bash
# chain_scale4.sh — SCALE-终局：4 epoch 等 token 对局（预注册见 REPORT_v35.md「预注册：SCALE-终局」）
#   A. GDN 320k 步（bs16，4 epoch）→ B. dms 160k 步（bs32，4 epoch）→ C. 整理 3 epoch 中途点
#   D. 官方 bench → E. 判读 → F. 解码一致性/O(1)
# 每个阶段有自己的停滞看门狗：日志静默超过阈值即判停并终止该阶段（2026-11-29 bench 卡死 16 分钟的教训）。
# 任一阶段失败即停链。全部输出写仓库目录，checkpoint 写 E: 盘。
cd /mnt/f/OpenASH2605
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
ROOT=/mnt/e/OpenASH_loom
ST="$ROOT/scale4_status.txt"
echo "scale4 chain start $(date '+%F %T')" > "$ST"

fail() { echo "scale4 chain FAILED at $1 $(date '+%F %T')" >> "$ST"; exit 1; }

watchdog() {   # $1 = 被监视日志  $2 = 静默阈值秒  $3 = 阶段进程 pid
  local log="$1" max="$2" pid="$3"
  while kill -0 "$pid" 2>/dev/null; do
    if [ -f "$log" ]; then
      local age=$(( $(date +%s) - $(stat -c %Y "$log") ))
      if [ $age -gt $max ]; then
        echo "scale4 STALL: $log silent for ${age}s at $(date '+%F %T') -> killing stage" >> "$ST"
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
  watchdog "$log" "$max" "$pid" &
  local wpid=$!
  wait $pid; local rc=$?
  kill "$wpid" 2>/dev/null; wait "$wpid" 2>/dev/null
  echo "scale4 $name exit=$rc $(date '+%F %T')" >> "$ST"
  return $rc
}

# ---------- A. GDN 320k（bs16 × 320k = 1.966B tokens；中途存档每 80k 步 = 每 epoch） ----------
GLOG="$ROOT/full_gdn_320k_wsl.log"
run_stage GDN "$GLOG" "$GLOG" 1800 \
    wsl_venv/bin/python -u train_gdn160k.py --steps 320000 --eval_every 8000 --save_every 80000 \
        --out "$ROOT/full_gdn_320k" || fail A-GDN

# ---------- B. dms 160k（bs32 × 160k = 1.966B tokens；旗舰真实配方；中途存档每 40k 步 = 每 epoch） ----------
DLOG="$ROOT/full_v53dms_160k_wsl.log"
run_stage DMS "$DLOG" "$DLOG" 1800 \
    wsl_venv/bin/python -u train_ab.py --arch v53dms --steps 160000 --warmup 800 --eval_every 8000 \
        --save_every 40000 --anchor_lambda 3e-6 --seq_len 384 --batch_size 32 \
        --data minimind_data/pretrain_cached_1270238_384.pt --out "$ROOT/full_v53dms_160k" || fail B-DMS

# ---------- C. 3 epoch 中途点整理成 bench 可读的目录（bench 以 <key>/model.pt 寻址） ----------
mkdir -p "$ROOT/full_gdn_240k" "$ROOT/full_v53dms_120k"
cp "$ROOT/full_gdn_320k/model_step240000.pt" "$ROOT/full_gdn_240k/model.pt" || fail C-copy-gdn
cp "$ROOT/full_v53dms_160k/model_step120000.pt" "$ROOT/full_v53dms_120k/model.pt" || fail C-copy-dms
echo "scale4 C interim checkpoints prepared $(date '+%F %T')" >> "$ST"

# ---------- D. 官方 bench（四个模型同场） ----------
run_stage BENCH probe_scale_bench.run probe_scale_bench.out 900 bash run_scale_bench.sh || fail D-bench

# ---------- E. 判读 ----------
run_stage VERDICT verdict_scale.out verdict_scale.out 600 \
    wsl_venv/bin/python -u verdict_scale.py || fail E-verdict

# ---------- F. 解码一致性 + O(1)（dms@160k） ----------
run_stage DECODE test_dms160k_decode.run test_dms160k_decode.out 900 \
    env DECODE_MODELS="dms@160k:v53dms:$ROOT/full_v53dms_160k/model.pt" bash run_test_loom_decode.sh test_dms160k_decode.out || fail F-decode

echo "scale4 chain DONE $(date '+%F %T')" >> "$ST"
