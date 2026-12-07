#!/bin/bash
# chain_nope.sh — NOPE-1：dmk 去掉输入端位置嵌入（dmn@80k）对 dmk@80k 的配对筛选（80k 步 = 2 epochs，同数值路径、同 span 同种子）
#   → 官方四探针 bench → L=2048 逐位置探针 → 判读。预注册见 REPORT_v35.md「预注册：NOPE-1」。
#   发射条件：放行标记 E:\OpenASH_loom\NOPE_GO（预注册提交后才放）。
#   数值路径：第二批 + 第三批加速全开，两条臂相同（与 dmk@80k 旧档的默认数值路径不同，所以 dmk 也从头重训一条作为配对对照）。
#   阶段 0 在空闲 GPU 上重跑冒烟，失败则不发射。之后与 chain_recall4.sh 相同：续训存档每 4000 步、崩溃自动续训（≤8 次）、
#   两段式看门狗；dmn 有 40k 守门（只杀不捧）：第 40000 步的验证 ppl 超过 dmk 同步数的 +5% 即终止。
cd /mnt/f/OpenASH2605
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OPENASH_CE_BF16_BWD=1 OPENASH_TRITON_FUSE=1 OPENASH_FLA_BF16_IN=1 OPENASH_CE_BF16_GEMM=1
export OPENASH_TRITON_FUSE2=1 OPENASH_CE_FWD_CHUNK=1024 OPENASH_CE_BWD_CHUNK=4096
ROOT=/mnt/e/OpenASH_loom
ST="$ROOT/nope_status.txt"
GO="$ROOT/NOPE_GO"
BENCH_KEYS="full_v53dmn_80k,full_v53dmk_80k_g3,full_v53dmk_80k,full_gdn_160k"
echo "nope chain start $(date '+%F %T')" >> "$ST"
fail() { echo "nope chain FAILED at $1 $(date '+%F %T')" >> "$ST"; exit 1; }

until [ -f "$GO" ]; do sleep 120; done
echo "nope go marker present $(date '+%F %T')" >> "$ST"
if pgrep -f "[t]rain_ab.py|[t]rain_gdn160k.py|[t]rain_sft.py|[t]rain_grpo" > /dev/null; then
  echo "nope: another training process is alive - refusing" >> "$ST"; fail 0-precondition
fi

# ---- 源码完整性门：只比内容（忽略换行符与权限位）----
if ! git -c core.autocrlf=true -c core.filemode=false diff --quiet --ignore-cr-at-eol HEAD -- '*.py' '*.sh' 2>/dev/null; then
  echo "nope: tracked source files differ from git HEAD - refusing to launch $(date '+%F %T')" >> "$ST"
  git -c core.autocrlf=true -c core.filemode=false diff --stat --ignore-cr-at-eol HEAD -- '*.py' '*.sh' 2>/dev/null >> "$ST"
  fail 0-source-drift
fi
echo "nope source integrity gate passed (tracked .py/.sh content == HEAD $(git rev-parse --short HEAD)) $(date '+%F %T')" >> "$ST"
free_kb=$(df -k /mnt/e | awk 'NR==2 {print $4}')
echo "nope E: free ${free_kb} KB（两条臂各约 1.7 GB）$(date '+%F %T')" >> "$ST"
if [ "${free_kb:-0}" -lt 3600000 ]; then echo "nope: less than 3.6 GB free on E: - refusing" >> "$ST"; fail 0-disk; fi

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
        echo "nope STALL: $log silent for ${age}s at $(date '+%F %T') -> killing stage" >> "$ST"
        pkill -P "$pid" 2>/dev/null; kill "$pid" 2>/dev/null
        return 1
      fi
    else
      if [ $(( $(date +%s) - t_start )) -gt 2700 ]; then
        echo "nope STALL: $log never created after 2700s at $(date '+%F %T') -> killing stage" >> "$ST"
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
  echo "nope $name start $(date '+%F %T')" >> "$ST"
  "$@" > "$out" 2>&1 &
  local pid=$!
  local base=0; [ -f "$log" ] && base=$(stat -c %s "$log")
  watchdog "$log" "$pid" "$base" "$max" &
  local wpid=$!
  wait $pid; local rc=$?
  kill "$wpid" 2>/dev/null; wait "$wpid" 2>/dev/null
  echo "nope $name exit=$rc $(date '+%F %T')" >> "$ST"
  return $rc
}

# ---- 阶段 0：空闲 GPU 上的冒烟 ----
rm -f smoke_nope.out
run_stage SMOKE smoke_nope.out smoke_nope.out 1800 wsl_venv/bin/python -u smoke_nope.py fused || fail 0-smoke
grep -q "NOPE SMOKE PASS" smoke_nope.out || fail 0-smoke-nopass

# 40k 守门：日志出现第 40000 步的验证值后，ppl 高于给定的线即终止（只杀不捧）
gate40() {   # $1 名称  $2 训练进程 pid  $3 日志  $4 输出目录  $5 线（ppl）
  local name="$1" pid="$2" log="$3" out="$4" line="$5"
  while kill -0 "$pid" 2>/dev/null; do
    if grep -q -E "step +40000 \|" "$log" 2>/dev/null; then
      local ppl
      ppl=$(grep -A1 -E "step +40000 \|" "$log" | grep -E ">> val" | tail -1 | sed -E 's/.*ppl ([0-9.]+).*/\1/')
      if [ -n "$ppl" ]; then
        if awk -v p="$ppl" -v l="$line" 'BEGIN { exit !(p > l) }'; then
          echo "nope $name KILLED at the 40k gate: val ppl $ppl > $line $(date '+%F %T')" >> "$ST"
          touch "$out/KILLED_40k"
          pkill -P "$pid" 2>/dev/null; kill "$pid" 2>/dev/null
        else
          echo "nope $name passed the 40k gate: val ppl $ppl (line $line) $(date '+%F %T')" >> "$ST"
        fi
        break
      fi
    fi
    sleep 60
  done
}

train_arm() {   # $1 名称  $2 arch  $3 输出目录名  $4 守门线（空 = 不守门）  返回 0=完成 3=被守门终止 1=失败
  local name="$1" arch="$2" dir="$3" line="$4"
  local out="$ROOT/$dir" log="$ROOT/${dir}_wsl.log"
  local attempt=0
  while [ $attempt -lt 8 ]; do
    attempt=$((attempt + 1))
    if [ -f "$out/KILLED_40k" ]; then
      echo "nope $name: 40k-gate kill marker present - not restarting $(date '+%F %T')" >> "$ST"
      return 3
    fi
    local extra=()
    [ -f "$out/resume_latest.pt" ] && extra=(--resume_from "$out/resume_latest.pt")
    local n=0
    until gpu_ok; do
      n=$((n + 1))
      [ $n -ge 10 ] && { echo "nope $name: CUDA stack unusable after 10 checks $(date '+%F %T')" >> "$ST"; return 1; }
      echo "nope $name: CUDA sanity check failed, waiting 120 s (check $n) $(date '+%F %T')" >> "$ST"
      sleep 120
    done
    local base=0; [ -f "$log" ] && base=$(stat -c %s "$log")
    echo "nope $name attempt $attempt start $(date '+%F %T') resume=${extra[*]:-none}" >> "$ST"
    wsl_venv/bin/python -u train_ab.py --arch "$arch" --steps 80000 --warmup 800 --eval_every 8000 \
        --resume_every 4000 --anchor_lambda 3e-6 --seq_len 384 --batch_size 32 --fused_adam \
        --data minimind_data/pretrain_cached_1270238_384.pt --out "$out" "${extra[@]}" >> "$log" 2>&1 &
    local pid=$!
    watchdog "$log" "$pid" "$base" 1800 &
    local wpid=$!
    if [ -n "$line" ]; then
      gate40 "$name" "$pid" "$log" "$out" "$line" &
      local gpid=$!
    fi
    wait $pid; local rc=$?
    kill "$wpid" 2>/dev/null; wait "$wpid" 2>/dev/null
    [ -n "$line" ] && { wait "$gpid" 2>/dev/null; }
    local last
    last=$(grep -E "step +[0-9]+ \|" "$log" | tail -1 | awk '{print $3}')
    echo "nope $name attempt $attempt exit=$rc last_step=${last:-none} $(date '+%F %T')" >> "$ST"
    if [ $rc -eq 0 ]; then
      echo "nope $name done (attempt $attempt) $(date '+%F %T')" >> "$ST"
      return 0
    fi
    if [ -f "$out/KILLED_40k" ]; then
      echo "nope $name stopped by the 40k gate $(date '+%F %T')" >> "$ST"
      return 3
    fi
    sleep 90
  done
  return 1
}

# ---- A. 配对对照：dmk 在新数值路径下从头重训 ----
train_arm dmk v53dmk full_v53dmk_80k_g3 ""; rc_a=$?
echo "nope dmk result rc=$rc_a (0 done / 1 failed) $(date '+%F %T')" >> "$ST"
[ $rc_a -ne 0 ] && fail A-dmk
# 守门线 = dmk 第 40000 步的验证 ppl × 1.05
LINE=$(grep -A1 -E "step +40000 \|" "$ROOT/full_v53dmk_80k_g3_wsl.log" | grep -E ">> val" | tail -1 | sed -E 's/.*ppl ([0-9.]+).*/\1/' | awk '{printf "%.3f", $1 * 1.05}')
echo "nope 40k gate line for dmn: $LINE $(date '+%F %T')" >> "$ST"
[ -n "$LINE" ] || fail A-gateline

# ---- B. dmn：去掉输入端位置嵌入 ----
train_arm dmn v53dmn full_v53dmn_80k "$LINE"; rc_b=$?
echo "nope dmn result rc=$rc_b (0 done / 3 killed at 40k / 1 failed) $(date '+%F %T')" >> "$ST"
[ $rc_b -eq 1 ] && fail B-dmn

# ---- C. 官方四探针 bench（不开加速开关）+ L=2048 逐位置探针 ----
if [ $rc_b -eq 0 ]; then
  export BENCH_KEYS
  echo "nope bench BENCH_KEYS=$BENCH_KEYS" >> "$ST"
  run_stage BENCH probe_nope_bench.run probe_nope_bench.out 1800 bash run_nope_bench.sh || fail C-bench
  run_stage POS2048 probe_pos2048.run probe_pos2048.out 1800 wsl_venv/bin/python -u probe_pos2048.py || fail C-pos2048
  cp pos2048_results.json v35_release/results/pos2048_nope_dmn.json && echo "nope pos2048 archived $(date '+%F %T')" >> "$ST"
fi
run_stage VERDICT verdict_nope.out verdict_nope.out 600 wsl_venv/bin/python -u verdict_nope.py || fail D-verdict
echo "nope chain DONE $(date '+%F %T')" >> "$ST"
