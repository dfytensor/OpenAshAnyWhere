#!/bin/bash
# chain_dense_ctrl.sh — CTRL-1 正对照链：「赢稠密 FFN」战役第 0 步。
#   复现门（同脚本 FFN=2016 跑 200 步，须与 cm_0 逐步一致）→ ctrl_3072 → ctrl_4096 → verdict_dense_ctrl.py 机械判读。
#   每臂 28,000 步 = 344M 严格单 epoch，协议与 train_cm_moe_v3.py 逐项相同。放行标记：E:\OpenASH_loom\CTRL_GO。
cd /mnt/f/OpenASH2605 || exit 3
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
ROOT=/mnt/e/OpenASH_loom
OUT_ROOT="$ROOT/dense_ctrl"
ST="$ROOT/ctrl_status.txt"
GO="$ROOT/CTRL_GO"
mkdir -p "$OUT_ROOT"
: > "$OUT_ROOT/train.out"
echo "ctrl chain start $(date '+%F %T')" >> "$ST"
fail() { echo "ctrl chain FAILED at $1 $(date '+%F %T')" >> "$ST"; exit 1; }

until [ -f "$GO" ]; do sleep 120; done
echo "ctrl go marker present $(date '+%F %T')" >> "$ST"
if pgrep -f "[t]rain_ab.py|[t]rain_gdn160k.py|[t]rain_sest_scale.py|[t]rain_cm_moe|[t]rain_ufw.py|[t]rain_dense_ctrl.py" > /dev/null; then
  echo "ctrl: another training process is alive - refusing" >> "$ST"; fail 0-precondition
fi
if ! git -c core.autocrlf=true -c core.filemode=false diff --quiet --ignore-cr-at-eol HEAD -- '*.py' '*.sh' 2>/dev/null; then
  echo "ctrl: tracked source files differ from git HEAD - refusing $(date '+%F %T')" >> "$ST"
  fail 0-source-drift
fi
echo "ctrl source integrity gate passed (HEAD $(git rev-parse --short HEAD)) $(date '+%F %T')" >> "$ST"
free_kb=$(df -k /mnt/e | awk 'NR==2 {print $4}')
echo "ctrl E: free ${free_kb} KB $(date '+%F %T')" >> "$ST"
if [ "${free_kb:-0}" -lt 20000000 ]; then echo "ctrl: less than 20 GB free on E: - refusing" >> "$ST"; fail 0-disk; fi

run_point() {   # $1 tag  $2 FFN 宽度  $3 最多尝试次数  $4 额外参数
  local tag="$1" inter="$2" tries="$3" extra="$4"
  local dir="$OUT_ROOT/$tag" log="$OUT_ROOT/${tag}.log" attempt=0 rc=1
  if [ -f "$dir/metrics.json" ]; then echo "ctrl $tag already complete - skipping $(date '+%F %T')" >> "$ST"; return 0; fi
  while [ $attempt -lt $tries ]; do
    attempt=$((attempt + 1))
    rm -rf "$dir"
    echo "ctrl $tag attempt $attempt start (FFN inter=$inter) $(date '+%F %T')" >> "$ST"
    wsl_venv/bin/python -u train_dense_ctrl.py --tag "$tag" --inter "$inter" \
        --steps 28000 --warmup 800 --eval_every 4000 --batch_size 32 --seq_len 384 --lr 3e-4 --init_seed 2024 --span_seed 23 \
        --out "$dir" $extra 2>&1 | tee -a "$OUT_ROOT/train.out" > "$log"
    rc=${PIPESTATUS[0]}
    echo "ctrl $tag attempt $attempt exit=$rc $(date '+%F %T')" >> "$ST"
    [ $rc -eq 0 ] && [ -f "$dir/metrics.json" ] && return 0
    sleep 60
  done
  fail "train-$tag"
}

# 0) 复现门：同脚本、FFN=2016、前 200 步，须与 cm_0 的第 1 / 200 步 train loss 逐点一致
run_point ctrl_2016_sanity 2016 2 "--stop_after 200"
wsl_venv/bin/python -u verdict_dense_ctrl.py --sanity > "$OUT_ROOT/sanity.out" 2>&1
rc_s=$?
cat "$OUT_ROOT/sanity.out" >> "$ST"
[ $rc_s -eq 0 ] || fail 0-reproduction-gate

# 1) 两条加宽臂
run_point ctrl_3072 3072 3 ""
run_point ctrl_4096 4096 3 ""

echo "ctrl VERDICT start $(date '+%F %T')" >> "$ST"
wsl_venv/bin/python -u verdict_dense_ctrl.py > verdict_dense_ctrl.out 2>&1
echo "ctrl VERDICT exit=$? $(date '+%F %T')" >> "$ST"
echo "ctrl chain DONE $(date '+%F %T')" >> "$ST"
