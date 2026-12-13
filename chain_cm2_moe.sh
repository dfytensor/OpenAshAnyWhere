#!/bin/bash
# chain_cm2_moe.sh — OpenASH-SSD 阶段二 v2：等 FLOPs 拆分 FFN + DeepSeek-V3 Sigmoid 无辅助损失偏置负载均衡
#   复用了已完备的 cm_0 基线（同数据、同种子、同代码路径），也可独立重跑；这里把 cm_0 拷贝进来作同口径基线（或直跑 cm2_4/16/64 省 1 小时！）
#   为确保 100% 严格自包含配对，仍顺序跑 cm2_0 / cm2_4 / cm2_16 / cm2_64（cm2_0 如已存在则跳过）。
cd /mnt/f/OpenASH2605
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
ROOT=/mnt/e/OpenASH_loom
OUT_ROOT="$ROOT/cm2_scale"
ST="$ROOT/cm2_status.txt"
GO="$ROOT/CM2_GO"
mkdir -p "$OUT_ROOT"
echo "cm2 chain start $(date '+%F %T')" >> "$ST"
fail() { echo "cm2 chain FAILED at $1 $(date '+%F %T')" >> "$ST"; exit 1; }

until [ -f "$GO" ]; do sleep 120; done
echo "cm2 go marker present $(date '+%F %T')" >> "$ST"
if pgrep -f "[t]rain_ab.py|[t]rain_gdn160k.py|[t]rain_sest_scale.py|[t]rain_cm_moe" > /dev/null; then
  echo "cm2: another training process is alive - refusing" >> "$ST"; fail 0-precondition
fi
if ! git -c core.autocrlf=true -c core.filemode=false diff --quiet --ignore-cr-at-eol HEAD -- '*.py' '*.sh' 2>/dev/null; then
  echo "cm2: tracked source files differ from git HEAD - refusing $(date '+%F %T')" >> "$ST"
  fail 0-source-drift
fi
echo "cm2 source integrity gate passed (HEAD $(git rev-parse --short HEAD)) $(date '+%F %T')" >> "$ST"
free_kb=$(df -k /mnt/e | awk 'NR==2 {print $4}')
echo "cm2 E: free ${free_kb} KB $(date '+%F %T')" >> "$ST"
if [ "${free_kb:-0}" -lt 25000000 ]; then echo "cm2: less than 25 GB free on E: - refusing" >> "$ST"; fail 0-disk; fi

run_point() {
  local tag="$1" ne="$2" extra="$3"
  local dir="$OUT_ROOT/$tag"
  local log="$OUT_ROOT/${tag}.log"
  if [ -f "$dir/metrics.json" ] && [ -f "$dir/model.pt" ]; then
    echo "cm2 $tag already complete - skipping $(date '+%F %T')" >> "$ST"
    return 0
  fi
  echo "cm2 $tag start (E=$ne) $(date '+%F %T')" >> "$ST"
  wsl_venv/bin/python -u train_cm_moe_v2.py --tag "$tag" --num_experts "$ne" --shared_inter 1024 --expert_inter 1024 \
      --chunk_size 32 --lookahead 16 --bias_lr 0.005 --steps 28000 --warmup 800 --eval_every 4000 \
      --batch_size 32 --seq_len 384 --lr 3e-4 --init_seed 2024 --span_seed 23 \
      --out "$dir" $extra > "$log" 2>&1
  local rc=$?
  echo "cm2 $tag exit=$rc $(date '+%F %T')" >> "$ST"
  [ $rc -eq 0 ] && [ -f "$dir/metrics.json" ] || fail "train-$tag"
}

run_point cm2_0  0  ""
run_point cm2_4  4  ""
run_point cm2_16 16 ""
run_point cm2_64 64 "--export_bin"

echo "cm2 SSD_BENCH start $(date '+%F %T')" >> "$ST"
wsl_venv/bin/python -u bench_cm2_ssd.py "$OUT_ROOT/cm2_64/cm_experts.bin" > bench_cm2_ssd.out 2>&1
rc_b=$?
echo "cm2 SSD_BENCH exit=$rc_b $(date '+%F %T')" >> "$ST"
[ $rc_b -eq 0 ] || fail ssd-bench

echo "cm2 VERDICT start $(date '+%F %T')" >> "$ST"
wsl_venv/bin/python -u verdict_cm_moe_v2.py > verdict_cm_moe_v2.out 2>&1
rc_v=$?
echo "cm2 VERDICT exit=$rc_v $(date '+%F %T')" >> "$ST"
echo "cm2 chain DONE $(date '+%F %T')" >> "$ST"
