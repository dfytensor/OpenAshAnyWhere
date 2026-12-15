#!/bin/bash
# chain_ufw.sh <name> <train_ufw.py args...> — Ultra-FineWeb-zh 上的长跑：冒烟 → 训练（崩溃 / 卡死后自动从 resume.pt 续）
#   → BPB 评测（最终权重，及 MiniCPM5-1B-Base 若已下载）→ 汇总。
#   训练参数原样传给 train_ufw.py（--out 由本脚本追加）。放行标记：E:\OpenASH_loom\<NAME>_GO。
cd /mnt/f/OpenASH2605 || exit 3
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
NAME="$1"; shift
ARGS="$@"
UP=$(echo "$NAME" | tr a-z A-Z)
ROOT=/mnt/e/OpenASH_loom
OUT="$ROOT/$NAME"
ST="$ROOT/${NAME}_status.txt"
GO="$ROOT/${UP}_GO"
MINICPM=/mnt/f/OpenASH_data/models/MiniCPM5-1B-Base
mkdir -p "$OUT"
echo "$NAME chain start $(date '+%F %T')" >> "$ST"
fail() { echo "$NAME chain FAILED at $1 $(date '+%F %T')" >> "$ST"; exit 1; }

until [ -f "$GO" ]; do sleep 120; done
echo "$NAME go marker present $(date '+%F %T')" >> "$ST"
if pgrep -f "[t]rain_ab.py|[t]rain_gdn160k.py|[t]rain_sest_scale.py|[t]rain_cm_moe|[t]rain_ufw.py|[t]rain_dense_ctrl.py" > /dev/null; then
  echo "$NAME: another training process is alive - refusing" >> "$ST"; fail 0-precondition
fi
if ! git -c core.autocrlf=true -c core.filemode=false diff --quiet --ignore-cr-at-eol HEAD -- '*.py' '*.sh' 2>/dev/null; then
  echo "$NAME: tracked source files differ from git HEAD - refusing $(date '+%F %T')" >> "$ST"
  fail 0-source-drift
fi
echo "$NAME source integrity gate passed (HEAD $(git rev-parse --short HEAD)) $(date '+%F %T')" >> "$ST"
free_kb=$(df -k /mnt/e | awk 'NR==2 {print $4}')
echo "$NAME E: free ${free_kb} KB $(date '+%F %T')" >> "$ST"
if [ "${free_kb:-0}" -lt 20000000 ]; then echo "$NAME: less than 20 GB free on E: - refusing" >> "$ST"; fail 0-disk; fi

gpu_ok() {
  wsl_venv/bin/python -c "import torch; x = torch.ones(64, 64, device='cuda'); assert float((x @ x).sum().item()) == 262144.0" > /dev/null 2>&1
}

# ---- 阶段 0：冒烟（60 步，含一次评测与一次续训存档）；已有 resume.pt 的续训不重跑 ----
if [ ! -f "$OUT/resume.pt" ]; then
  rm -rf "$OUT/_smoke" smoke_ufw.out
  echo "$NAME SMOKE start $(date '+%F %T')" >> "$ST"
  # 第 1 段：从头跑 60 步（含评测与一次续训存档）；第 2 段：不带 --fresh 再跑到 120 步，必须从第 60 步续上
  wsl_venv/bin/python -u train_ufw.py $ARGS --stop_after 60 --fresh --out "$OUT/_smoke" > smoke_ufw.out 2>&1
  rc1=$?
  wsl_venv/bin/python -u train_ufw.py $ARGS --stop_after 120 --out "$OUT/_smoke" >> smoke_ufw.out 2>&1
  rc2=$?
  ok_s=0
  [ $rc1 -eq 0 ] && [ $rc2 -eq 0 ] && grep -q '"msg": "done"' smoke_ufw.out && grep -q '"msg": "resumed", "from_step": 60' smoke_ufw.out && ok_s=1
  rm -rf "$OUT/_smoke"
  if [ $ok_s -ne 1 ]; then
    echo "$NAME SMOKE FAILED (rc $rc1 / $rc2) $(date '+%F %T')" >> "$ST"; fail 0-smoke
  fi
  echo "$NAME SMOKE PASS (60 steps from scratch + resume to 120) $(date '+%F %T')" >> "$ST"
else
  echo "$NAME SMOKE skipped: resume.pt present $(date '+%F %T')" >> "$ST"
fi

watchdog() {   # $1 日志  $2 进程 pid  $3 静默阈值秒
  local log="$1" pid="$2" max="$3" t_start; t_start=$(date +%s)
  while kill -0 "$pid" 2>/dev/null; do
    if [ -f "$log" ]; then
      local age=$(( $(date +%s) - $(stat -c %Y "$log") ))
      if [ $age -gt $max ]; then
        echo "$NAME STALL: $log silent for ${age}s -> killing attempt $(date '+%F %T')" >> "$ST"
        pkill -P "$pid" 2>/dev/null; kill "$pid" 2>/dev/null
        return 1
      fi
    elif [ $(( $(date +%s) - t_start )) -gt 3600 ]; then
      echo "$NAME STALL: $log never updated after 3600s -> killing attempt $(date '+%F %T')" >> "$ST"
      pkill -P "$pid" 2>/dev/null; kill "$pid" 2>/dev/null
      return 1
    fi
    sleep 60
  done
  return 0
}

# ---- 阶段 A：训练（最多 60 次尝试；train_ufw.py 自己从 resume.pt 续，数据顺序只由步数决定）----
attempt=0
while [ $attempt -lt 60 ]; do
  attempt=$((attempt + 1))
  if [ -f "$OUT/KILLED_GATE" ]; then echo "$NAME stopped by the kill gate $(date '+%F %T')" >> "$ST"; fail A-gate; fi
  if grep -q '"msg": "done"' "$OUT/log.jsonl" 2>/dev/null; then break; fi
  n=0
  until gpu_ok; do
    n=$((n + 1))
    [ $n -ge 10 ] && { echo "$NAME: CUDA stack unusable after 10 checks $(date '+%F %T')" >> "$ST"; fail A-cuda; }
    echo "$NAME: CUDA sanity check failed, waiting 120 s (check $n) $(date '+%F %T')" >> "$ST"
    sleep 120
  done
  echo "$NAME attempt $attempt start $(date '+%F %T')" >> "$ST"
  wsl_venv/bin/python -u train_ufw.py $ARGS --out "$OUT" >> "$OUT/train.out" 2>&1 &
  pid=$!
  [ -f "$OUT/log.jsonl" ] && touch "$OUT/log.jsonl"
  watchdog "$OUT/log.jsonl" "$pid" 3600 &
  wpid=$!
  wait $pid; rc=$?
  kill "$wpid" 2>/dev/null; wait "$wpid" 2>/dev/null
  echo "$NAME attempt $attempt exit=$rc $(date '+%F %T')" >> "$ST"
  grep -q '"msg": "done"' "$OUT/log.jsonl" 2>/dev/null && break
  [ -f "$OUT/KILLED_GATE" ] && { echo "$NAME stopped by the kill gate $(date '+%F %T')" >> "$ST"; fail A-gate; }
  sleep 60
done
grep -q '"msg": "done"' "$OUT/log.jsonl" 2>/dev/null || fail A-train

# ---- 阶段 B：BPB（最终权重；MiniCPM5-1B-Base 作参照）与汇总 ----
echo "$NAME BPB start $(date '+%F %T')" >> "$ST"
BENCH_ARGS="--ufw_dir $OUT --out bpb_$NAME"
[ -f "$MINICPM/model-00000-of-00001.safetensors" ] && [ -f "$MINICPM/tokenizer.json" ] && BENCH_ARGS="$BENCH_ARGS --minicpm $MINICPM"
wsl_venv/bin/python -u eval_bpb.py $BENCH_ARGS > "$ROOT/${NAME}_bpb.out" 2>&1
echo "$NAME BPB exit=$? $(date '+%F %T')" >> "$ST"
wsl_venv/bin/python -u ufw_summary.py "$OUT" > "$ROOT/${NAME}_summary.out" 2>&1
echo "$NAME summary exit=$? $(date '+%F %T')" >> "$ST"
echo "$NAME chain DONE $(date '+%F %T')" >> "$ST"
