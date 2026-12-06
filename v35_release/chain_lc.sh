#!/bin/bash
# chain_lc.sh — LC-1 长序列续训：dmk@160k 与 GDN@320k 各续训 1 亿 token（窗长 2048，同 span 同种子，同学习率规则）
#   → bench（续训后的两者 + 两个父模型，同场配对）→ 判读 → 趋势 bench（中间 checkpoint，只记录）。
#   预注册见 REPORT_v35.md「预注册：LC-1 长序列续训」。
#   源码完整性门 → 冒烟（同一个 HEAD 只跑一次）→ A. dmk 续训（每 500 步存续训档，可续跑）→
#   B. GDN 续训（脚本没有续训档：失败则删掉半成品从头重来）→ bench → 判读 → 趋势 bench。
cd /mnt/f/OpenASH2605
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# 两个加速项与 RECALL-5 相同（只改数值末位，验证数字见 REPORT）；dmk 与 GDN 的前向都走同一套交叉熵，口径一致
export OPENASH_CE_BF16_BWD=1
export OPENASH_TRITON_FUSE=1
ROOT=/mnt/e/OpenASH_loom
ST="$ROOT/lc_status.txt"
echo "lc chain start $(date '+%F %T')" >> "$ST"
fail() { echo "lc chain FAILED at $1 $(date '+%F %T')" >> "$ST"; exit 1; }

if pgrep -f "train_ab.py|train_gdn160k.py|train_sft.py|train_grpo" > /dev/null; then
  echo "lc: another training process is alive - refusing" >> "$ST"; fail 0-precondition
fi
# ---- 源码完整性门：只比内容（忽略换行符与权限位）----
if ! git -c core.autocrlf=true -c core.filemode=false diff --quiet --ignore-cr-at-eol HEAD -- '*.py' '*.sh' 2>/dev/null; then
  echo "lc: tracked source files differ from git HEAD - refusing to launch $(date '+%F %T')" >> "$ST"
  git -c core.autocrlf=true -c core.filemode=false diff --stat --ignore-cr-at-eol HEAD -- '*.py' '*.sh' >> "$ST" 2>/dev/null
  fail 0-source-drift
fi
HEAD_NOW=$(git rev-parse --short HEAD)
echo "lc source integrity gate passed (tracked .py/.sh content == HEAD $HEAD_NOW) $(date '+%F %T')" >> "$ST"

STEPS=8139; BS=6; LEN=2048; LR=3e-5; WARM=300; SEED=777
DATA_REL=minimind_data/pretrain_cached_1270238_384.pt
DATA_ABS=/mnt/f/OpenASH2605/minimind_data/pretrain_cached_1270238_384.pt
DMK_OUT="$ROOT/full_v53dmk_160k_lc100m"; DMK_LOG="$ROOT/full_v53dmk_160k_lc100m_wsl.log"
GDN_OUT="$ROOT/full_gdn_320k_lc100m";   GDN_LOG="$ROOT/full_gdn_320k_lc100m_wsl.log"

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
        echo "lc STALL: $log silent for ${age}s at $(date '+%F %T') -> killing stage" >> "$ST"
        pkill -P "$pid" 2>/dev/null; kill "$pid" 2>/dev/null
        return 1
      fi
    else
      if [ $(( $(date +%s) - t_start )) -gt 2700 ]; then
        echo "lc STALL: $log never created after 2700s at $(date '+%F %T') -> killing stage" >> "$ST"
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
  echo "lc $name start $(date '+%F %T')" >> "$ST"
  "$@" > "$out" 2>&1 &
  local pid=$!
  local base=0; [ -f "$log" ] && base=$(stat -c %s "$log")
  watchdog "$log" "$pid" "$base" "$max" &
  local wpid=$!
  wait $pid; local rc=$?
  kill "$wpid" 2>/dev/null; wait "$wpid" 2>/dev/null
  echo "lc $name exit=$rc $(date '+%F %T')" >> "$ST"
  return $rc
}

# ---- 阶段 0：冒烟（采样器一致性、父模型权重严格加载、窗长 2048 两步）；同一个 HEAD 只跑一次 ----
PREV_HEAD=$(grep -o 'lc smoke passed at HEAD [0-9a-f]*' "$ST" 2>/dev/null | tail -1 | awk '{print $6}')
if [ "$PREV_HEAD" = "$HEAD_NOW" ]; then
  echo "lc smoke skipped (relaunch; already passed at HEAD $HEAD_NOW) $(date '+%F %T')" >> "$ST"
else
  rm -f smoke_lc.out
  run_stage SMOKE smoke_lc.run smoke_lc.out 1800 bash run_py.sh smoke_lc.py || fail 0-smoke
  grep -q "LC SMOKE DONE" smoke_lc.out || fail 0-smoke-nodone
  echo "lc smoke passed at HEAD $HEAD_NOW $(date '+%F %T')" >> "$ST"
fi

# ---- 阶段 A：dmk@160k 续训（每 500 步存续训档；每 2000 步存 checkpoint；虚拟机被打掉后从续训档接着跑）----
run_dmk() {
  local attempt=0
  while [ $attempt -lt 8 ]; do
    attempt=$((attempt + 1))
    local extra=()
    [ -f "$DMK_OUT/resume_latest.pt" ] && extra=(--resume_from "$DMK_OUT/resume_latest.pt")
    local n=0
    until gpu_ok; do
      n=$((n + 1))
      [ $n -ge 10 ] && { echo "lc dmk: CUDA stack unusable after 10 checks $(date '+%F %T')" >> "$ST"; return 1; }
      echo "lc dmk: CUDA sanity check failed, waiting 120 s (check $n) $(date '+%F %T')" >> "$ST"
      sleep 120
    done
    local base=0; [ -f "$DMK_LOG" ] && base=$(stat -c %s "$DMK_LOG")
    echo "lc dmk attempt $attempt start $(date '+%F %T') resume=${extra[*]:-none}" >> "$ST"
    wsl_venv/bin/python -u train_ab.py --arch v53dmk --init_from "$ROOT/full_v53dmk_160k/model.pt" \
        --seq_len $LEN --batch_size $BS --steps $STEPS --lr $LR --warmup $WARM \
        --eval_every 2000 --save_every 2000 --resume_every 500 --span_seed $SEED --anchor_lambda 3e-6 \
        --data $DATA_REL --out "$DMK_OUT" "${extra[@]}" >> "$DMK_LOG" 2>&1 &
    local pid=$!
    watchdog "$DMK_LOG" "$pid" "$base" 1800 &
    local wpid=$!
    wait $pid; local rc=$?
    kill "$wpid" 2>/dev/null; wait "$wpid" 2>/dev/null
    echo "lc dmk attempt $attempt exit=$rc $(date '+%F %T')" >> "$ST"
    if [ $rc -eq 0 ]; then
      echo "lc dmk done (attempt $attempt) $(date '+%F %T')" >> "$ST"
      rm -f "$DMK_OUT/resume_latest.pt"        # 训练已完成，续训档（1.17 GB）不再需要
      return 0
    fi
    sleep 60
  done
  return 1
}
run_dmk || fail A-dmk

# ---- 阶段 B：GDN@320k 续训（同窗长、同步数、同批大小、同 span 种子、同学习率规则；没有续训档，失败则从头重来）----
run_gdn() {
  local attempt=0
  while [ $attempt -lt 3 ]; do
    attempt=$((attempt + 1))
    local n=0
    until gpu_ok; do
      n=$((n + 1))
      [ $n -ge 10 ] && { echo "lc gdn: CUDA stack unusable after 10 checks $(date '+%F %T')" >> "$ST"; return 1; }
      sleep 120
    done
    echo "lc gdn attempt $attempt start $(date '+%F %T')" >> "$ST"
    wsl_venv/bin/python -u train_gdn160k.py --init_from "$ROOT/full_gdn_320k/model.pt" \
        --seq_len $LEN --batch_size $BS --steps $STEPS --lr $LR --warmup $WARM \
        --eval_every 2000 --save_every 2000 --span_seed $SEED \
        --data $DATA_ABS --out "$GDN_OUT" > "$GDN_LOG" 2>&1 &
    local pid=$!
    watchdog "$GDN_LOG" "$pid" 0 1800 &
    local wpid=$!
    wait $pid; local rc=$?
    kill "$wpid" 2>/dev/null; wait "$wpid" 2>/dev/null
    echo "lc gdn attempt $attempt exit=$rc $(date '+%F %T')" >> "$ST"
    if [ $rc -eq 0 ]; then
      echo "lc gdn done (attempt $attempt) $(date '+%F %T')" >> "$ST"
      return 0
    fi
    rm -f "$GDN_OUT"/model*.pt                 # 半成品不作数：下一次从头
    sleep 60
  done
  return 1
}
run_gdn || fail B-gdn

# ---- 阶段 C：官方四探针（续训后的两者 + 两个父模型，同一进程同场配对）----
run_stage BENCH probe_lc_bench.run probe_lc_bench.out 900 bash run_lc_bench.sh || fail C-bench

# ---- 阶段 D：判读（预注册判据的机械执行）----
run_stage VERDICT verdict_lc.out verdict_lc.out 600 wsl_venv/bin/python -u verdict_lc.py || fail D-verdict

# ---- 阶段 E：趋势 bench（中间 checkpoint，非预注册，只记录；失败不影响判读）----
bash run_lc_trend.sh || echo "lc trend bench failed (non-preregistered; ignored) $(date '+%F %T')" >> "$ST"
echo "lc chain DONE $(date '+%F %T')" >> "$ST"
