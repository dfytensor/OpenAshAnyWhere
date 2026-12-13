#!/bin/bash
# chain_sest_scale.sh — OpenASH-SSD 阶段一：固定 106M GM-6 骨干，在严格 1-epoch 不重复语料（28,000 步 = 344M token）上
#   顺序跑完 4 点缩放曲线（0 / 50M / 200M / 1B S-EST 表）→ 真实 NVMe 异步预取推理测速 → 机械判读。
cd /mnt/f/OpenASH2605
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
ROOT=/mnt/e/OpenASH_loom
OUT_ROOT="$ROOT/sest_scale"
ST="$ROOT/sest_status.txt"
GO="$ROOT/SEST_GO"
mkdir -p "$OUT_ROOT"
echo "sest chain start $(date '+%F %T')" >> "$ST"
fail() { echo "sest chain FAILED at $1 $(date '+%F %T')" >> "$ST"; exit 1; }

until [ -f "$GO" ]; do sleep 120; done
echo "sest go marker present $(date '+%F %T')" >> "$ST"
if pgrep -f "[t]rain_ab.py|[t]rain_gdn160k.py|[t]rain_sest_scale.py" > /dev/null; then
  echo "sest: another training process is alive - refusing" >> "$ST"; fail 0-precondition
fi
if ! git -c core.autocrlf=true -c core.filemode=false diff --quiet --ignore-cr-at-eol HEAD -- '*.py' '*.sh' 2>/dev/null; then
  echo "sest: tracked source files differ from git HEAD - refusing $(date '+%F %T')" >> "$ST"
  fail 0-source-drift
fi
echo "sest source integrity gate passed (HEAD $(git rev-parse --short HEAD)) $(date '+%F %T')" >> "$ST"
free_kb=$(df -k /mnt/e | awk 'NR==2 {print $4}')
echo "sest E: free ${free_kb} KB $(date '+%F %T')" >> "$ST"
if [ "${free_kb:-0}" -lt 30000000 ]; then echo "sest: less than 30 GB free on E: (need 20 GB temp for 10B bench) - refusing" >> "$ST"; fail 0-disk; fi

run_point() {
  local tag="$1" rows="$2" extra="$3"
  local dir="$OUT_ROOT/$tag"
  local log="$OUT_ROOT/${tag}.log"
  if [ -f "$dir/metrics.json" ] && [ -f "$dir/model.pt" ]; then
    echo "sest $tag already complete - skipping $(date '+%F %T')" >> "$ST"
    return 0
  fi
  echo "sest $tag start (rows=$rows) $(date '+%F %T')" >> "$ST"
  wsl_venv/bin/python -u train_sest_scale.py --tag "$tag" --sest_rows "$rows" --steps 28000 --warmup 800 \
      --eval_every 4000 --batch_size 32 --seq_len 384 --lr 3e-4 --lr_sest 3e-3 --init_seed 2024 --span_seed 23 \
      --out "$dir" $extra > "$log" 2>&1
  local rc=$?
  echo "sest $tag exit=$rc $(date '+%F %T')" >> "$ST"
  [ $rc -eq 0 ] && [ -f "$dir/metrics.json" ] || fail "train-$tag"
}

run_point sest_0    0       ""
run_point sest_50m  393216  ""
run_point sest_200m 1572864 ""
run_point sest_1b   7864320 "--export_bin"

echo "sest NVME_BENCH start $(date '+%F %T')" >> "$ST"
wsl_venv/bin/python -u bench_ssd_prefetch.py "$OUT_ROOT/sest_1b/sest_table.bin" "$OUT_ROOT/sest_1b/model.pt" > bench_ssd_prefetch.out 2>&1
rc_b=$?
echo "sest NVME_BENCH exit=$rc_b $(date '+%F %T')" >> "$ST"
[ $rc_b -eq 0 ] || fail nvme-bench

echo "sest VERDICT start $(date '+%F %T')" >> "$ST"
wsl_venv/bin/python -u verdict_sest_scale.py > verdict_sest_scale.out 2>&1
rc_v=$?
echo "sest VERDICT exit=$rc_v $(date '+%F %T')" >> "$ST"
echo "sest chain DONE $(date '+%F %T')" >> "$ST"
