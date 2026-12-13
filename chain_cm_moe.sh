#!/bin/bash
# chain_cm_moe.sh — OpenASH-SSD 阶段二：Chunk-Sticky Macro-MoE（E=0/4/16/64，C=32，提前半块 Lookahead=16）严格 1-epoch 缩放曲线
#   → 真实冷盘 O_DIRECT 双缓冲 10-chunk 流式生成测速（含 512 专家 4.94B / 9.66 GB 文件）→ 机械判读。
cd /mnt/f/OpenASH2605
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
ROOT=/mnt/e/OpenASH_loom
OUT_ROOT="$ROOT/cm_scale"
ST="$ROOT/cm_status.txt"
GO="$ROOT/CM_GO"
mkdir -p "$OUT_ROOT"
echo "cm chain start $(date '+%F %T')" >> "$ST"
fail() { echo "cm chain FAILED at $1 $(date '+%F %T')" >> "$ST"; exit 1; }

until [ -f "$GO" ]; do sleep 120; done
echo "cm go marker present $(date '+%F %T')" >> "$ST"
if pgrep -f "[t]rain_ab.py|[t]rain_gdn160k.py|[t]rain_sest_scale.py|[t]rain_cm_moe.py" > /dev/null; then
  echo "cm: another training process is alive - refusing" >> "$ST"; fail 0-precondition
fi
if ! git -c core.autocrlf=true -c core.filemode=false diff --quiet --ignore-cr-at-eol HEAD -- '*.py' '*.sh' 2>/dev/null; then
  echo "cm: tracked source files differ from git HEAD - refusing $(date '+%F %T')" >> "$ST"
  fail 0-source-drift
fi
echo "cm source integrity gate passed (HEAD $(git rev-parse --short HEAD)) $(date '+%F %T')" >> "$ST"
free_kb=$(df -k /mnt/e | awk 'NR==2 {print $4}')
echo "cm E: free ${free_kb} KB $(date '+%F %T')" >> "$ST"
if [ "${free_kb:-0}" -lt 25000000 ]; then echo "cm: less than 25 GB free on E: - refusing" >> "$ST"; fail 0-disk; fi

run_point() {
  local tag="$1" ne="$2" extra="$3"
  local dir="$OUT_ROOT/$tag"
  local log="$OUT_ROOT/${tag}.log"
  if [ -f "$dir/metrics.json" ] && [ -f "$dir/model.pt" ]; then
    echo "cm $tag already complete - skipping $(date '+%F %T')" >> "$ST"
    return 0
  fi
  echo "cm $tag start (E=$ne) $(date '+%F %T')" >> "$ST"
  wsl_venv/bin/python -u train_cm_moe.py --tag "$tag" --num_experts "$ne" --expert_inter 1024 \
      --chunk_size 32 --lookahead 16 --aux_coef 0.02 --steps 28000 --warmup 800 --eval_every 4000 \
      --batch_size 32 --seq_len 384 --lr 3e-4 --init_seed 2024 --span_seed 23 \
      --out "$dir" $extra > "$log" 2>&1
  local rc=$?
  echo "cm $tag exit=$rc $(date '+%F %T')" >> "$ST"
  [ $rc -eq 0 ] && [ -f "$dir/metrics.json" ] || fail "train-$tag"
}

run_point cm_0  0  ""
run_point cm_4  4  ""
run_point cm_16 16 ""
run_point cm_64 64 "--export_bin"

echo "cm SSD_BENCH start $(date '+%F %T')" >> "$ST"
wsl_venv/bin/python -u bench_cm_ssd.py "$OUT_ROOT/cm_64/cm_experts.bin" > bench_cm_ssd.out 2>&1
rc_b=$?
echo "cm SSD_BENCH exit=$rc_b $(date '+%F %T')" >> "$ST"
[ $rc_b -eq 0 ] || fail ssd-bench

echo "cm VERDICT start $(date '+%F %T')" >> "$ST"
wsl_venv/bin/python -u verdict_cm_moe.py > verdict_cm_moe.out 2>&1
rc_v=$?
echo "cm VERDICT exit=$rc_v $(date '+%F %T')" >> "$ST"
echo "cm chain DONE $(date '+%F %T')" >> "$ST"
