#!/bin/bash
# gate_pkm.sh (temp) - only part 3 of gate_tests.sh (the three PKM table backends + eval_bpb on the host run + the default-path
# regression), rerun after the spm_host.py fixes. Sections 1-2 (accumulation, continuation) do not touch PKM and passed twice.
cd /mnt/f/OpenASH2605 || exit 3
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=wsl_venv/bin/python
R=/mnt/e/OpenASH_loom
TD=/var/tmp/openash_tables/_gate
BASE="--train_parts 1-2 --val_part 10 --eval_every 120 --full_every 120 --save_every 120 --snapshot_every 100000 --val_windows 64 --init_seed 2024 --span_seed 23 --lr 3e-4 --warmup 2000 --min_frac 0.1 --batch_size 32 --seq_len 384"
rm -rf $R/_gate_*; mkdir -p "$TD"
run() { local o="$R/$1"; shift; $PY -u train_ufw.py "$@" --out "$o" > "$o.out" 2>&1
  echo "$1 rc=$? | $(grep -c '"msg": "done"' "$o/log.jsonl" 2>/dev/null) done"
  grep -v -i 'warn' "$o.out" | grep -i -E 'error|traceback' | head -n 3; }
echo "=== 3) table backends (PKM, bf16 moments) ==="
PKM="--model pkm --pkm_layers 1,2,3,4 --pkm_side 512 --pkm_dv 512 --pkm_k 8 --pkm_shrink 1536 --pkm_opt_dtype bf16"
run _gate_tgpu  $PKM $BASE --steps 120 --fresh
run _gate_thm   $PKM $BASE --steps 120 --pkm_table host_moments --fresh
run _gate_thost $PKM $BASE --steps 120 --pkm_table host --pkm_table_dir "$TD" --fresh
echo "--- eval_bpb.py on the three runs ---"
for r in tgpu thm thost; do $PY -u eval_bpb.py --ufw_dir $R/_gate_$r --out /tmp/_gate_bpb 2>&1 | grep -v -i 'warn' | grep -E 'BPB|Error' | tail -n 1; done
echo "--- default-path regression: eval_bpb.py on DA10 with no new options (must still give BPB 1.2233) ---"
$PY -u eval_bpb.py --ufw_dir $R/ufw_da10 --out /tmp/_gate_da10 2>&1 | grep -v -i 'warn' | tail -n 1
echo "--- files: host run ---"; ls $R/_gate_thost | tr '\n' ' '; echo; ls -la "$TD" | awk 'NR>1 {printf "%s %.0f MB\n", $9, $5/1048576}'
echo "--- files: host_moments run ---"; ls $R/_gate_thm | tr '\n' ' '; echo
echo "=== summary ==="
$PY /mnt/c/Users/Administrator/AppData/Local/Temp/opencode/gate_summary.py | tail -n 4
rm -rf $R/_gate_* /tmp/_gate_bpb.out /tmp/_gate_bpb.json /tmp/_gate_da10.out /tmp/_gate_da10.json; rm -rf "$TD"; rmdir /var/tmp/openash_tables 2>/dev/null
echo "gate (PKM part) done; scratch removed"
