#!/bin/bash
# unlock_ab.sh (temp) - one controlled run of the real UFW-DS40 training step, for the GPU-unlock A/B.
# usage (inside WSL): unlock_ab.sh <label> [steps=1000]
# Arguments are the frozen UFW-DS40 chain arguments (ufw_ds40.chain_args.sh) + --stop_after N --fresh --out <scratch>.
# Writes only to /mnt/f/nvuu_kit/ab/<label> (F: has the most free space; the end-of-run resume.pt is ~6 GB).
# Refuses if any training / eval process is alive. Never touches the repo or any chain output.
label="$1"; N="${2:-1000}"
[ -n "$label" ] || { echo "usage: unlock_ab.sh <label> [steps]"; exit 2; }
cd /mnt/f/OpenASH2605 || exit 3
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
if pgrep -f "[t]rain_ufw.py|[t]rain_ab.py|[t]rain_gdn160k.py|[t]rain_sest_scale.py|[t]rain_cm_moe|[t]rain_dense_ctrl.py|[e]val_bpb.py|[e]val_bpb_ref.py" > /dev/null; then
  echo "REFUSING: another training / eval process is alive"; exit 4
fi
OUT=/mnt/f/nvuu_kit/ab/$label
rm -rf "$OUT"; mkdir -p "$OUT"
q() { nvidia-smi --query-gpu="$1" --format=csv,noheader 2>&1; }
{ date '+%F %T'; q power.limit; q clocks_throttle_reasons.sw_power_cap; q temperature.gpu; q driver_version; } > "$OUT/gpu_before.txt"
nvidia-smi --query-gpu=timestamp,power.draw,temperature.gpu,clocks.sm,clocks.mem,utilization.gpu,clocks_throttle_reasons.active --format=csv,noheader,nounits -l 1 > "$OUT/power.csv" 2>&1 &
MON=$!
wsl_venv/bin/python -u train_ufw.py --model pkm --num_layers 10 --pkm_layers 3,5,7,9 --pkm_side 512 --pkm_dv 512 --pkm_k 8 \
    --pkm_shrink 1504 --pkm_opt_dtype bf16 --lr_pkm 1e-3 \
    --train_parts 19,21-40 --val_part 10 --steps 971858 --snapshot_every 100000 \
    --init_resume_from /mnt/e/OpenASH_loom/ufw_ds20/resume.pt \
    --lr 3e-4 --warmup 2000 --min_frac 0.1 --batch_size 32 --seq_len 384 \
    --eval_every 5000 --full_every 25000 --save_every 10000 --val_windows 1024 --init_seed 2024 --span_seed 23 \
    --stop_after "$N" --fresh --out "$OUT" > "$OUT/train.out" 2>&1
RC=$?
kill $MON 2>/dev/null
{ date '+%F %T'; q power.limit; q clocks_throttle_reasons.sw_power_cap; q temperature.gpu; } > "$OUT/gpu_after.txt"
echo "rc=$RC label=$label steps=$N"
grep -E '"val384"|"msg": "done"|"msg": "resumed"|"msg": "continued"|Error|error' "$OUT/log.jsonl" 2>/dev/null | tail -n 5
date '+%F %T'
exit $RC
