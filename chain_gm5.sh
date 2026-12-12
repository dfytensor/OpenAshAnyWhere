#!/bin/bash
# chain_gm5.sh — GM-5：gm5（arch gdnm5 = 官方 FLA GDN 主干 + 带精确标签校验的双头 EST：2-gram + 3-gram，各 16384 槽位；无线性 MEM 旁路）。
#   对 GDN 公平配方（FAIR-1 A 臂）的配对对局：协议与 GM-3 / GM-4 逐项相同（bs32、span 种子 23、160k 步、同数据顺序、
#   同学习率调度、每 8000 步在 384 / 1024 / 2048 三个长度上验证；默认初始化种子 2024）。
#   → 官方四探针 bench（GDN 公平配方、GM-3、GM-3R、dye2@80k、dmk@160k 同场参照）→ L=2048 逐位置探针 → 判读（verdict_fair.py + verdict_gm5_extra.py）。
#   预注册见 REPORT_v35.md「📐 预注册：GM-5」。发射条件：放行标记 E:\OpenASH_loom\GM5_GO（预注册提交后才放）。
cd /mnt/f/OpenASH2605
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OPENASH_CE_BF16_BWD=1 OPENASH_TRITON_FUSE=1 OPENASH_FLA_BF16_IN=1 OPENASH_CE_BF16_GEMM=1
export OPENASH_TRITON_FUSE2=1 OPENASH_TRITON_FUSE3=1 OPENASH_TRITON_FUSE4=1 OPENASH_TRITON_FUSE5=1
export OPENASH_CE_FWD_CHUNK=1024 OPENASH_CE_BWD_CHUNK=4096
ROOT=/mnt/e/OpenASH_loom
ST="$ROOT/gm5_status.txt"
GO="$ROOT/GM5_GO"
G_DIR="full_gdn_bs32_160k"
echo "gm5 chain start $(date '+%F %T')" >> "$ST"
fail() { echo "gm5 chain FAILED at $1 $(date '+%F %T')" >> "$ST"; exit 1; }

until [ -f "$GO" ]; do sleep 120; done
echo "gm5 go marker present $(date '+%F %T')" >> "$ST"
if pgrep -f "[t]rain_ab.py|[t]rain_gdn160k.py|[t]rain_sft.py|[t]rain_grpo" > /dev/null; then
  echo "gm5: another training process is alive - refusing" >> "$ST"; fail 0-precondition
fi

# ---- 源码完整性门：只比内容（忽略换行符与权限位）----
if ! git -c core.autocrlf=true -c core.filemode=false diff --quiet --ignore-cr-at-eol HEAD -- '*.py' '*.sh' 2>/dev/null; then
  echo "gm5: tracked source files differ from git HEAD - refusing to launch $(date '+%F %T')" >> "$ST"
  git -c core.autocrlf=true -c core.filemode=false diff --stat --ignore-cr-at-eol HEAD -- '*.py' '*.sh' 2>/dev/null >> "$ST"
  fail 0-source-drift
fi
echo "gm5 source integrity gate passed (tracked .py/.sh content == HEAD $(git rev-parse --short HEAD)) $(date '+%F %T')" >> "$ST"
free_kb=$(df -k /mnt/e | awk 'NR==2 {print $4}')
echo "gm5 E: free ${free_kb} KB（一条臂约 1.7 GB）$(date '+%F %T')" >> "$ST"
if [ "${free_kb:-0}" -lt 3600000 ]; then echo "gm5: less than 3.6 GB free on E: - refusing" >> "$ST"; fail 0-disk; fi

gpu_ok() {
  wsl_venv/bin/python -c "import torch; x = torch.ones(64, 64, device='cuda'); assert float((x @ x).sum().item()) == 262144.0" > /dev/null 2>&1
}

watchdog() {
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
        echo "gm5 STALL: $log silent for ${age}s at $(date '+%F %T') -> killing stage" >> "$ST"
        pkill -P "$pid" 2>/dev/null; kill "$pid" 2>/dev/null
        return 1
      fi
    else
      if [ $(( $(date +%s) - t_start )) -gt 2700 ]; then
        echo "gm5 STALL: $log never created after 2700s at $(date '+%F %T') -> killing stage" >> "$ST"
        pkill -P "$pid" 2>/dev/null; kill "$pid" 2>/dev/null
        return 1
      fi
    fi
    sleep 60
  done
  return 0
}

run_stage() {
  local name="$1" out="$2" log="$3" max="$4"; shift 4
  echo "gm5 $name start $(date '+%F %T')" >> "$ST"
  "$@" > "$out" 2>&1 &
  local pid=$!
  local base=0; [ -f "$log" ] && base=$(stat -c %s "$log")
  watchdog "$log" "$pid" "$base" "$max" &
  local wpid=$!
  wait $pid; local rc=$?
  kill "$wpid" 2>/dev/null; wait "$wpid" 2>/dev/null
  echo "gm5 $name exit=$rc $(date '+%F %T')" >> "$ST"
  return $rc
}

# ---- 阶段 0：空闲 GPU 上的冒烟（仅首发；续训重拉跳过）----
if [ -f "$ROOT/full_gdnm5_160k/resume_latest.pt" ]; then
  echo "gm5 SMOKE skipped: resuming an interrupted run (resume archive present) $(date '+%F %T')" >> "$ST"
else
  rm -f smoke_gm5.out
  run_stage SMOKE smoke_gm5.run smoke_gm5.out 1800 bash smoke_gm5.sh || fail 0-smoke
  grep -q "GM5 SMOKE PASS" smoke_gm5.out || fail 0-smoke-nopass
fi

gate40() {
  local name="$1" pid="$2" log="$3" out="$4" line="$5"
  while kill -0 "$pid" 2>/dev/null; do
    if grep -q -E "step +40000 \|" "$log" 2>/dev/null; then
      local ppl
      ppl=$(grep -A1 -E "step +40000 \|" "$log" | grep -E ">> val" | tail -1 | sed -E 's/.*ppl ([0-9.]+).*/\1/')
      if [ -n "$ppl" ]; then
        if awk -v p="$ppl" -v l="$line" 'BEGIN { exit !(p > l) }'; then
          echo "gm5 $name KILLED at the 40k gate: val ppl $ppl > $line $(date '+%F %T')" >> "$ST"
          touch "$out/KILLED_40k"
          pkill -P "$pid" 2>/dev/null; kill "$pid" 2>/dev/null
        else
          echo "gm5 $name passed the 40k gate: val ppl $ppl (line $line) $(date '+%F %T')" >> "$ST"
        fi
        break
      fi
    fi
    sleep 60
  done
}

train_arm() {
  local name="$1" arch="$2" dir="$3" line="$4" anchor="$5"
  local out="$ROOT/$dir" log="$ROOT/${dir}_wsl.log"
  local attempt=0
  while [ $attempt -lt 8 ]; do
    attempt=$((attempt + 1))
    if [ -f "$out/KILLED_40k" ]; then
      echo "gm5 $name: 40k-gate kill marker present - not restarting $(date '+%F %T')" >> "$ST"
      return 3
    fi
    if [ -f "$out/model.pt" ] && [ -f "$out/train_log.json" ]; then
      echo "gm5 $name: final artifacts already present - skipping training $(date '+%F %T')" >> "$ST"
      return 0
    fi
    local extra=()
    [ -f "$out/resume_latest.pt" ] && extra=(--resume_from "$out/resume_latest.pt")
    local n=0
    until gpu_ok; do
      n=$((n + 1))
      [ $n -ge 10 ] && { echo "gm5 $name: CUDA stack unusable after 10 checks $(date '+%F %T')" >> "$ST"; return 1; }
      echo "gm5 $name: CUDA sanity check failed, waiting 120 s (check $n) $(date '+%F %T')" >> "$ST"
      sleep 120
    done
    local base=0; [ -f "$log" ] && base=$(stat -c %s "$log")
    echo "gm5 $name attempt $attempt start $(date '+%F %T') resume=${extra[*]:-none}" >> "$ST"
    wsl_venv/bin/python -u train_ab.py --arch "$arch" --steps 160000 --warmup 800 --eval_every 8000 \
        --resume_every 4000 --anchor_lambda "$anchor" --seq_len 384 --batch_size 32 --fused_adam --eval_lengths 1024,2048 \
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
    echo "gm5 $name attempt $attempt exit=$rc last_step=${last:-none} $(date '+%F %T')" >> "$ST"
    if [ $rc -eq 0 ]; then
      echo "gm5 $name done (attempt $attempt) $(date '+%F %T')" >> "$ST"
      return 0
    fi
    if [ -f "$out/KILLED_40k" ]; then
      echo "gm5 $name stopped by the 40k gate $(date '+%F %T')" >> "$ST"
      return 3
    fi
    sleep 90
  done
  return 1
}

# ---- A. gm5：与 GDN 公平配方完全相同的协议（bs32、种子 23、160k 步）；守门线 = GDN 公平配方第 40000 步 × 1.05 ----
LINE=$(grep -A1 -E "step +40000 \|" "$ROOT/full_gdn_bs32_160k_wsl.log" | grep -E ">> val" | tail -1 | sed -E 's/.*ppl ([0-9.]+).*/\1/' | awk '{printf "%.3f", $1 * 1.05}')
echo "gm5 40k gate line: $LINE $(date '+%F %T')" >> "$ST"
[ -n "$LINE" ] || fail A-gateline
train_arm gm5 gdnm5 full_gdnm5_160k "$LINE" 0; rc_a=$?
echo "gm5 result rc=$rc_a (0 done / 3 killed at 40k / 1 failed) $(date '+%F %T')" >> "$ST"
[ $rc_a -eq 1 ] && fail A-gm5

# ---- B. 官方四探针 bench（不开加速开关）+ L=2048 逐位置探针 + 判读 ----
if [ $rc_a -eq 0 ]; then
  export BENCH_KEYS="full_gdnm5_160k,full_gdn_bs32_160k,full_gdnm3_160k,full_gdnm3_s2_160k,full_v53dye2_80k,full_v53dmk_160k"
  echo "gm5 bench BENCH_KEYS=$BENCH_KEYS" >> "$ST"
  run_stage BENCH probe_gm5_bench.run probe_gm5_bench.out 1800 bash run_gm5_bench.sh || fail B-bench
  run_stage POS2048 probe_pos2048.run probe_pos2048.out 1800 wsl_venv/bin/python -u probe_pos2048.py || fail B-pos2048
  cp pos2048_results.json v35_release/results/pos2048_gm5.json && echo "gm5 pos2048 archived $(date '+%F %T')" >> "$ST"
fi
run_stage VERDICT verdict_gm5.out verdict_gm5.out 600 env FAIR_CONTESTANT=gdnm5 FAIR_RESULTS=v35_release/results/longrange_results_gm5.json FAIR_POS2048=v35_release/results/pos2048_gm5.json wsl_venv/bin/python -u verdict_fair.py || fail C-verdict
wsl_venv/bin/python -u verdict_gm5_extra.py > verdict_gm5_extra.out 2>&1
echo "gm5 VERDICT_EXTRA exit=$? $(date '+%F %T')" >> "$ST"
echo "gm5 chain DONE $(date '+%F %T')" >> "$ST"
