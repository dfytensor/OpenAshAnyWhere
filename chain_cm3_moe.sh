#!/bin/bash
# chain_cm3_moe.sh — OpenASH-SSD 阶段二 v3：等 FLOPs 拆分 + 归一化 Top-1 路由（w≡1）+ Aux-Loss-Free 偏置均衡
cd /mnt/f/OpenASH2605
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
ROOT=/mnt/e/OpenASH_loom
OUT_ROOT="$ROOT/cm3_scale"
ST="$ROOT/cm3_status.txt"
GO="$ROOT/CM3_GO"
mkdir -p "$OUT_ROOT"
echo "cm3 chain start $(date '+%F %T')" >> "$ST"
fail() { echo "cm3 chain FAILED at $1 $(date '+%F %T')" >> "$ST"; exit 1; }

until [ -f "$GO" ]; do sleep 120; done
echo "cm3 go marker present $(date '+%F %T')" >> "$ST"
if pgrep -f "[t]rain_ab.py|[t]rain_gdn160k.py|[t]rain_sest_scale.py|[t]rain_cm_moe" > /dev/null; then
  echo "cm3: another training process is alive - refusing" >> "$ST"; fail 0-precondition
fi
if ! git -c core.autocrlf=true -c core.filemode=false diff --quiet --ignore-cr-at-eol HEAD -- '*.py' '*.sh' 2>/dev/null; then
  echo "cm3: tracked source files differ from git HEAD - refusing $(date '+%F %T')" >> "$ST"
  fail 0-source-drift
fi
echo "cm3 source integrity gate passed (HEAD $(git rev-parse --short HEAD)) $(date '+%F %T')" >> "$ST"
free_kb=$(df -k /mnt/e | awk 'NR==2 {print $4}')
echo "cm3 E: free ${free_kb} KB $(date '+%F %T')" >> "$ST"
if [ "${free_kb:-0}" -lt 25000000 ]; then echo "cm3: less than 25 GB free on E: - refusing" >> "$ST"; fail 0-disk; fi

# cm3_0：复用逐位相同的 E=0 基线（cm_0）
mkdir -p "$OUT_ROOT/cm3_0"
if [ ! -f "$OUT_ROOT/cm3_0/metrics.json" ]; then
  cp "$ROOT/cm_scale/cm_0/model.pt" "$OUT_ROOT/cm3_0/model.pt"
  cp "$ROOT/cm_scale/cm_0/metrics.json" "$OUT_ROOT/cm3_0/metrics.json"
fi

run_point() {
  local tag="$1" ne="$2" extra="$3"
  local dir="$OUT_ROOT/$tag"
  local log="$OUT_ROOT/${tag}.log"
  if [ -f "$dir/metrics.json" ] && [ -f "$dir/model.pt" ]; then
    echo "cm3 $tag already complete - skipping $(date '+%F %T')" >> "$ST"
    return 0
  fi
  echo "cm3 $tag start (E=$ne) $(date '+%F %T')" >> "$ST"
  wsl_venv/bin/python -u train_cm_moe_v3.py --tag "$tag" --num_experts "$ne" --shared_inter 1024 --expert_inter 1024 \
      --chunk_size 32 --lookahead 16 --bias_lr 0.005 --z_coef 1e-3 --kill_step 20000 --kill_line 8.169 \
      --steps 28000 --warmup 800 --eval_every 4000 \
      --batch_size 32 --seq_len 384 --lr 3e-4 --init_seed 2024 --span_seed 23 \
      --out "$dir" $extra > "$log" 2>&1
  local rc=$?
  echo "cm3 $tag exit=$rc $(date '+%F %T')" >> "$ST"
  [ $rc -eq 0 ] && [ -f "$dir/metrics.json" ] || fail "train-$tag"
}

# 执行顺序：16 → 4 → 64（最有信息量的点先出；判读不依赖顺序）
run_point cm3_16 16 ""
run_point cm3_4  4  ""
run_point cm3_64 64 "--export_bin"

echo "cm3 SSD_BENCH start $(date '+%F %T')" >> "$ST"
wsl_venv/bin/python -u bench_cm3_ssd.py "$OUT_ROOT/cm3_64/cm_experts.bin" > bench_cm3_ssd.out 2>&1
rc_b=$?
echo "cm3 SSD_BENCH exit=$rc_b $(date '+%F %T')" >> "$ST"
[ $rc_b -eq 0 ] || fail ssd-bench

echo "cm3 VERDICT start $(date '+%F %T')" >> "$ST"
CM3_ROOT="$OUT_ROOT" wsl_venv/bin/python -u verdict_cm_moe_v3.py > verdict_cm_moe_v3.out 2>&1
rc_v=$?
echo "cm3 VERDICT exit=$rc_v $(date '+%F %T')" >> "$ST"
echo "cm3 chain DONE $(date '+%F %T')" >> "$ST"
