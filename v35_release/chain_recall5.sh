#!/bin/bash
# chain_recall5.sh — RECALL-5 筛选：状态位置码本 dmp@80k（80k 步 = 2 epochs）→ bench → 判读
#   预注册见 REPORT_v35.md「预注册：RECALL-5 筛选」。协议与 dms@80k / dmk@80k 逐项相同（bs32、warmup 800、anchor 3e-6）。
#   优化器：AdamW（2026-12-05 学习率探测：Muon 0.01 / 0.02 / 0.04 在 3000 步处不优于 AdamW，不采用）。
#   源码完整性门 → 空闲 GPU 上完整冒烟（smoke_dmp.py，失败即不发射）→ 训练（续训存档每 1000 步、写后 CRC 即验、
#   崩溃自动续训 ≤8 次、两段式看门狗、40k 守门只杀不捧）→ bench → 判读。
cd /mnt/f/OpenASH2605
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# v5.3-CEB / v5.3-TF（2026-12-05）：训练步的两个加速项——交叉熵反向的两个大矩阵乘走 bf16；RMSNorm / 门控输出级 / SwiGLU
#   三条逐元素链的 Triton 融合。都只改数值末位（验证数字见 REPORT「RECALL-5 预注册」），默认关闭；本链显式打开，
#   冒烟 / 训练 / bench 全程用同一套开关。续训存档间隔从 4000 步改为 1000 步：本机的 CPU 机器检查会随机打掉 WSL 虚拟机，
#   每次崩溃丢的步数从最多 30 分钟降到最多 8 分钟。
export OPENASH_CE_BF16_BWD=1
export OPENASH_TRITON_FUSE=1
ROOT=/mnt/e/OpenASH_loom
ST="$ROOT/recall5_status.txt"
echo "recall5 chain start $(date '+%F %T')" >> "$ST"
fail() { echo "recall5 chain FAILED at $1 $(date '+%F %T')" >> "$ST"; exit 1; }

if pgrep -f "train_ab.py|train_gdn160k.py|train_sft.py|train_grpo" > /dev/null; then
  echo "recall5: another training process is alive - refusing" >> "$ST"; fail 0-precondition
fi
# ---- 源码完整性门：只比内容（忽略换行符与权限位）；教训见 chain_recall4.sh ----
if ! git -c core.autocrlf=true -c core.filemode=false diff --quiet --ignore-cr-at-eol HEAD -- '*.py' '*.sh' 2>/dev/null; then
  echo "recall5: tracked source files differ from git HEAD - refusing to launch $(date '+%F %T')" >> "$ST"
  git -c core.autocrlf=true -c core.filemode=false diff --stat --ignore-cr-at-eol HEAD -- '*.py' '*.sh' 2>/dev/null >> "$ST"
  fail 0-source-drift
fi
echo "recall5 source integrity gate passed (tracked .py/.sh content == HEAD $(git rev-parse --short HEAD)) $(date '+%F %T')" >> "$ST"
HEAD_NOW=$(git rev-parse --short HEAD)
# 续训重启时跳过冒烟（2026-12-05 17:45）：本机的 CPU 机器检查 / WSL 服务崩溃会随机打掉虚拟机，每次重启都重跑 4 分钟的冒烟是浪费。
#   源码完整性门已保证工作区 == HEAD；HEAD 与上一次冒烟通过时相同，冒烟结论就仍然有效；HEAD 变了则照常重跑。
PREV_HEAD=$(grep -o 'smoke passed at HEAD [0-9a-f]*' "$ST" 2>/dev/null | tail -1 | awk '{print $5}')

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
        echo "recall5 STALL: $log silent for ${age}s at $(date '+%F %T') -> killing stage" >> "$ST"
        pkill -P "$pid" 2>/dev/null; kill "$pid" 2>/dev/null
        return 1
      fi
    else
      if [ $(( $(date +%s) - t_start )) -gt 2700 ]; then
        echo "recall5 STALL: $log never created after 2700s at $(date '+%F %T') -> killing stage" >> "$ST"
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
  echo "recall5 $name start $(date '+%F %T')" >> "$ST"
  "$@" > "$out" 2>&1 &
  local pid=$!
  local base=0; [ -f "$log" ] && base=$(stat -c %s "$log")
  watchdog "$log" "$pid" "$base" "$max" &
  local wpid=$!
  wait $pid; local rc=$?
  kill "$wpid" 2>/dev/null; wait "$wpid" 2>/dev/null
  echo "recall5 $name exit=$rc $(date '+%F %T')" >> "$ST"
  return $rc
}

# ---- 阶段 0：空闲 GPU 上的完整冒烟（参数量 / 钳位 / 位置敏感 / 解码一致性含放大测试 / 一步训练）----
if [ -f "$ROOT/full_v53dmp_80k/resume_latest.pt" ] && [ "$PREV_HEAD" = "$HEAD_NOW" ]; then
  echo "recall5 smoke skipped (relaunch; already passed at HEAD $HEAD_NOW) $(date '+%F %T')" >> "$ST"
else
  rm -f smoke_dmp.out
  run_stage SMOKE smoke_recall5.run smoke_dmp.out 1800 bash run_py.sh smoke_dmp.py || fail 0-smoke
  grep -q "DMP SMOKE DONE" smoke_dmp.out || fail 0-smoke-nodone
  echo "recall5 smoke passed at HEAD $HEAD_NOW $(date '+%F %T')" >> "$ST"
fi

gate40() {   # $1 名称  $2 训练进程 pid  $3 日志  $4 输出目录
  local name="$1" pid="$2" log="$3" out="$4"
  while kill -0 "$pid" 2>/dev/null; do
    if grep -q -E "step +40000 \|" "$log" 2>/dev/null; then
      local ppl
      ppl=$(grep -A1 -E "step +40000 \|" "$log" | grep -E ">> val" | tail -1 | sed -E 's/.*ppl ([0-9.]+).*/\1/')
      if [ -n "$ppl" ]; then
        if awk -v p="$ppl" 'BEGIN { exit !(p > 9.65) }'; then
          echo "recall5 $name KILLED at the 40k gate: val ppl $ppl > 9.65 $(date '+%F %T')" >> "$ST"
          touch "$out/KILLED_40k"
          pkill -P "$pid" 2>/dev/null; kill "$pid" 2>/dev/null
        else
          echo "recall5 $name passed the 40k gate: val ppl $ppl (line 9.65) $(date '+%F %T')" >> "$ST"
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
      echo "recall5 $name: 40k-gate kill marker present - not restarting $(date '+%F %T')" >> "$ST"
      return 3
    fi
    local extra=()
    [ -f "$out/resume_latest.pt" ] && extra=(--resume_from "$out/resume_latest.pt")
    local n=0
    until gpu_ok; do
      n=$((n + 1))
      [ $n -ge 10 ] && { echo "recall5 $name: CUDA stack unusable after 10 checks $(date '+%F %T')" >> "$ST"; return 1; }
      echo "recall5 $name: CUDA sanity check failed, waiting 120 s (check $n) $(date '+%F %T')" >> "$ST"
      sleep 120
    done
    local base=0; [ -f "$log" ] && base=$(stat -c %s "$log")
    echo "recall5 $name attempt $attempt start $(date '+%F %T') resume=${extra[*]:-none}" >> "$ST"
    wsl_venv/bin/python -u train_ab.py --arch "$arch" --steps 80000 --warmup 800 --eval_every 8000 \
        --resume_every 1000 --anchor_lambda 3e-6 --seq_len 384 --batch_size 32 \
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
    echo "recall5 $name attempt $attempt exit=$rc last_step=${last:-none} $(date '+%F %T')" >> "$ST"
    if [ $rc -eq 0 ]; then
      echo "recall5 $name done (attempt $attempt) $(date '+%F %T')" >> "$ST"
      return 0
    fi
    if [ -f "$out/KILLED_40k" ]; then
      echo "recall5 $name stopped by the 40k gate $(date '+%F %T')" >> "$ST"
      return 3
    fi
    sleep 90
  done
  return 1
}

train_variant dmp v53dmp; rc_p=$?
echo "recall5 dmp result rc=$rc_p (0 done / 3 killed at 40k / 1 failed) $(date '+%F %T')" >> "$ST"
[ $rc_p -eq 1 ] && fail A-dmp

if [ $rc_p -eq 0 ]; then
  export BENCH_KEYS="full_v53dmp_80k,full_v53dmk_80k,full_v53dms_80k,full_gdn_160k"
  echo "recall5 bench BENCH_KEYS=$BENCH_KEYS" >> "$ST"
  run_stage BENCH probe_recall5_bench.run probe_recall5_bench.out 900 bash run_recall5_bench.sh || fail C-bench
fi
run_stage VERDICT verdict_recall5.out verdict_recall5.out 600 wsl_venv/bin/python -u verdict_recall5.py || fail D-verdict
echo "recall5 chain DONE $(date '+%F %T')" >> "$ST"
