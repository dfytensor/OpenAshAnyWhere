#!/bin/bash
# chain_recall4.sh — RECALL-4 筛选：合并移位写入 dsb@80k（侧记忆移位 + MEM 头移位，80k 步 = 2 epochs）→ bench → 判读
#   预注册见 REPORT_v35.md「预注册：RECALL-4 筛选」。协议与 dms@80k / dmk@80k 逐项相同（bs32、warmup 800、anchor 3e-6）。
#   发射条件（二者缺一不可）：放行标记 E:\OpenASH_loom\RECALL4_GO（预注册提交后才放）+ RECALL-3 的判读已出且其链已结束。
#   阶段 0 在空闲 GPU 上重跑冒烟（与训练并行时的冒烟受显存上限约束，批很小）；失败则不发射。
#   之后与 chain_recall2.sh 相同：续训存档每 4000 步（写后 CRC 即验）、崩溃自动续训（≤8 次）、两段式看门狗、40k 守门（只杀不捧）。
cd /mnt/f/OpenASH2605
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
ROOT=/mnt/e/OpenASH_loom
ST="$ROOT/recall4_status.txt"
ST3="$ROOT/recall3_status.txt"
GO="$ROOT/RECALL4_GO"
echo "recall4 chain start $(date '+%F %T')" >> "$ST"
fail() { echo "recall4 chain FAILED at $1 $(date '+%F %T')" >> "$ST"; exit 1; }

# ---- 等待放行：标记存在 + RECALL-3 判读已出 + RECALL-3 链已结束（其 bench/解码测试不与训练并行）----
until [ -f "$GO" ]; do sleep 300; done
echo "recall4 go marker present $(date '+%F %T')" >> "$ST"
until grep -q "recall3 VERDICT exit=" "$ST3" 2>/dev/null && ! pgrep -f "bash chain_recall3.sh" > /dev/null; do sleep 120; done
if pgrep -f "train_ab.py|train_gdn160k.py" > /dev/null; then
  echo "recall4: another training process is alive after the RECALL-3 chain ended - refusing" >> "$ST"; fail 0-precondition
fi
echo "recall4 precondition met: RECALL-3 verdict out and its chain finished $(date '+%F %T')" >> "$ST"

# ---- 源码完整性门（2026-12-03）：本机出现多起 mtime 不变的静默数据损坏；发射前确认被跟踪的源码与 HEAD 一致 ----
#   只比内容：忽略换行符（CRLF/LF）与权限位。教训：首次发射时这里用了 WSL git 的默认设置，把 Windows 检出的 CRLF 文件
#   全判成改动（81 个文件、增删行数相等的假阳性），链在门口停了一次。
if ! git -c core.autocrlf=true -c core.filemode=false diff --quiet --ignore-cr-at-eol HEAD -- '*.py' '*.sh' 2>/dev/null; then
  echo "recall4: tracked source files differ from git HEAD - refusing to launch $(date '+%F %T')" >> "$ST"
  git -c core.autocrlf=true -c core.filemode=false diff --stat --ignore-cr-at-eol HEAD -- '*.py' '*.sh' 2>/dev/null >> "$ST"
  fail 0-source-drift
fi
echo "recall4 source integrity gate passed (tracked .py/.sh content == HEAD $(git rev-parse --short HEAD)) $(date '+%F %T')" >> "$ST"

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
        echo "recall4 STALL: $log silent for ${age}s at $(date '+%F %T') -> killing stage" >> "$ST"
        pkill -P "$pid" 2>/dev/null; kill "$pid" 2>/dev/null
        return 1
      fi
    else
      if [ $(( $(date +%s) - t_start )) -gt 2700 ]; then
        echo "recall4 STALL: $log never created after 2700s at $(date '+%F %T') -> killing stage" >> "$ST"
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
  echo "recall4 $name start $(date '+%F %T')" >> "$ST"
  "$@" > "$out" 2>&1 &
  local pid=$!
  local base=0; [ -f "$log" ] && base=$(stat -c %s "$log")
  watchdog "$log" "$pid" "$base" "$max" &
  local wpid=$!
  wait $pid; local rc=$?
  kill "$wpid" 2>/dev/null; wait "$wpid" 2>/dev/null
  echo "recall4 $name exit=$rc $(date '+%F %T')" >> "$ST"
  return $rc
}

# ---- 阶段 0：空闲 GPU 上的完整冒烟（四个变体：参数量、梯度、开关生效）----
run_stage SMOKE smoke_recall4.run smoke_shift.out 1800 bash run_py.sh smoke_shift.py || fail 0-smoke
grep -q "SHIFT SMOKE DONE" smoke_shift.out || fail 0-smoke-nodone

# 40k 守门：日志出现第 40000 步的验证值后，ppl > 9.65 即终止该变体（与 RECALL-2 同线：dms@80k 同步数 9.37 的 +3%）
gate40() {   # $1 名称  $2 训练进程 pid  $3 日志  $4 输出目录
  local name="$1" pid="$2" log="$3" out="$4"
  while kill -0 "$pid" 2>/dev/null; do
    if grep -q -E "step +40000 \|" "$log" 2>/dev/null; then
      local ppl
      ppl=$(grep -A1 -E "step +40000 \|" "$log" | grep -E ">> val" | tail -1 | sed -E 's/.*ppl ([0-9.]+).*/\1/')
      if [ -n "$ppl" ]; then
        if awk -v p="$ppl" 'BEGIN { exit !(p > 9.65) }'; then
          echo "recall4 $name KILLED at the 40k gate: val ppl $ppl > 9.65 $(date '+%F %T')" >> "$ST"
          touch "$out/KILLED_40k"
          pkill -P "$pid" 2>/dev/null; kill "$pid" 2>/dev/null
        else
          echo "recall4 $name passed the 40k gate: val ppl $ppl (line 9.65) $(date '+%F %T')" >> "$ST"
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
      echo "recall4 $name: 40k-gate kill marker present - not restarting $(date '+%F %T')" >> "$ST"
      return 3
    fi
    local extra=()
    [ -f "$out/resume_latest.pt" ] && extra=(--resume_from "$out/resume_latest.pt")
    local n=0
    until gpu_ok; do
      n=$((n + 1))
      [ $n -ge 10 ] && { echo "recall4 $name: CUDA stack unusable after 10 checks $(date '+%F %T')" >> "$ST"; return 1; }
      echo "recall4 $name: CUDA sanity check failed, waiting 120 s (check $n) $(date '+%F %T')" >> "$ST"
      sleep 120
    done
    local base=0; [ -f "$log" ] && base=$(stat -c %s "$log")
    echo "recall4 $name attempt $attempt start $(date '+%F %T') resume=${extra[*]:-none}" >> "$ST"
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
    echo "recall4 $name attempt $attempt exit=$rc last_step=${last:-none} $(date '+%F %T')" >> "$ST"
    if [ $rc -eq 0 ]; then
      echo "recall4 $name done (attempt $attempt) $(date '+%F %T')" >> "$ST"
      return 0
    fi
    if [ -f "$out/KILLED_40k" ]; then
      echo "recall4 $name stopped by the 40k gate $(date '+%F %T')" >> "$ST"
      return 3
    fi
    sleep 90
  done
  return 1
}

train_variant dsb v53dsb; rc_sb=$?
echo "recall4 dsb result rc=$rc_sb (0 done / 3 killed at 40k / 1 failed) $(date '+%F %T')" >> "$ST"
[ $rc_sb -eq 1 ] && fail A-dsb

if [ $rc_sb -eq 0 ]; then
  export BENCH_KEYS="full_v53dsb_80k,full_v53dmk_80k,full_v53dms_80k,full_gdn_160k"
  echo "recall4 bench BENCH_KEYS=$BENCH_KEYS" >> "$ST"
  run_stage BENCH probe_recall4_bench.run probe_recall4_bench.out 900 bash run_recall4_bench.sh || fail C-bench
fi
run_stage VERDICT verdict_recall4.out verdict_recall4.out 600 wsl_venv/bin/python -u verdict_recall4.py || fail D-verdict
echo "recall4 chain DONE $(date '+%F %T')" >> "$ST"
