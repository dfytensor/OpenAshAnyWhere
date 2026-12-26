#!/bin/bash
# gate_tests.sh (temp) - end-to-end checks of the wiring, on the free GPU, AFTER `wire_spm_host.py --apply` and when no chain runs.
#   Short runs (5-layer models, parts 1-2 / 3-4, hold-out part 10, 64 eval windows) into E:\OpenASH_loom\_gate_*; scratch removed at the end.
#   1) --accum 1 vs --accum 2 (same seed): ppl@384 at step 120 should agree up to run-to-run noise, VRAM lower with accum 2.
#   2) --init_resume_from: 60 steps in one dir, then a NEW dir continues from that resume.pt on other parts: a "continued" record with
#      origin_step 60, the LR schedule restarted (first LR = lr/warmup), the loss continuing from the loaded model, data from the new parts.
#   3) PKM with --pkm_table gpu / host_moments / host (same seed): ppl@384 at step 120 close; then eval_bpb.py on the host run (final snapshot).
cd /mnt/f/OpenASH2605 || exit 3
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=wsl_venv/bin/python
R=/mnt/e/OpenASH_loom
TD=/var/tmp/openash_tables/_gate
BASE="--train_parts 1-2 --val_part 10 --eval_every 120 --full_every 120 --save_every 120 --snapshot_every 100000 --val_windows 64 --init_seed 2024 --span_seed 23 --lr 3e-4 --warmup 2000 --min_frac 0.1 --batch_size 32 --seq_len 384"
rm -rf $R/_gate_*; mkdir -p "$TD"
run() {   # $1 = out dir name, rest = args
  local o="$R/$1"; shift
  $PY -u train_ufw.py "$@" --out "$o" > "$o.out" 2>&1
  echo "$1 rc=$? | $(grep -c '"msg": "done"' "$o/log.jsonl" 2>/dev/null) done | $(grep -o '"msg": "[a-z_]*"' "$o/log.jsonl" 2>/dev/null | sort -u | tr '\n' ' ')"
  grep -v -i 'warn' "$o.out" | grep -i -E 'error|traceback|unrecognized' | head -n 3
}
echo "=== 1) gradient accumulation ==="
run _gate_acc1 --model gm6 $BASE --steps 120 --accum 1 --fresh
run _gate_acc2 --model gm6 $BASE --steps 120 --accum 2 --fresh
echo "=== 2) continue from a finished run ==="
run _gate_c0 --model gm6 $BASE --steps 60 --fresh
run _gate_c1 --model gm6 --train_parts 3-4 --val_part 10 --eval_every 60 --full_every 60 --save_every 60 --snapshot_every 100000 --val_windows 64 \
    --init_seed 2024 --span_seed 23 --lr 3e-4 --warmup 2000 --min_frac 0.1 --batch_size 32 --seq_len 384 --steps 120 \
    --init_resume_from $R/_gate_c0/resume.pt
echo "=== 3) table backends (PKM, bf16 moments) ==="
PKM="--model pkm --pkm_layers 1,2,3,4 --pkm_side 512 --pkm_dv 512 --pkm_k 8 --pkm_shrink 1536 --pkm_opt_dtype bf16"
run _gate_tgpu  $PKM $BASE --steps 120 --fresh
run _gate_thm   $PKM $BASE --steps 120 --pkm_table host_moments --fresh
run _gate_thost $PKM $BASE --steps 120 --pkm_table host --pkm_table_dir "$TD" --fresh
echo "--- eval_bpb.py on the host-backend run (loads the final table snapshot) ---"
$PY -u eval_bpb.py --ufw_dir $R/_gate_thost --out /tmp/_gate_bpb 2>&1 | grep -v -i 'warn' | tail -n 3
echo "--- snapshot files written for the host run ---"
ls -la "$TD" 2>/dev/null | awk '{print $5, $9}' | tail -n +2
ls $R/_gate_thost | tr '\n' ' '; echo
echo "--- default-path regression: eval_bpb.py on DA10 with no new options (must still give BPB 1.2233) ---"
$PY -u eval_bpb.py --ufw_dir $R/ufw_da10 --out /tmp/_gate_da10 2>&1 | grep -v -i 'warn' | tail -n 1
echo "=== summary ==="
$PY /mnt/c/Users/Administrator/AppData/Local/Temp/opencode/gate_summary.py
echo "=== cleaning scratch ==="
rm -rf $R/_gate_* /tmp/_gate_bpb.out /tmp/_gate_bpb.json /tmp/_gate_da10.out /tmp/_gate_da10.json; rm -rf "$TD"; rmdir /var/tmp/openash_tables 2>/dev/null
echo "gate tests done; scratch removed"
