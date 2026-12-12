#!/bin/bash
# smoke_dye.sh — dye（dy + EST 头（精确槽位转移表，4096 个槽位））的冒烟：单元测试（与 dy 同一个 v53dye，smoke_lean.py）+ 300 步训练（种子由 $1 给出，默认 2024；
#   dy@80k 的协议与数值路径，含多长度验证与续训存档）。本脚本的全部输出（含结论）写 smoke_dye.out。
#   chain_dye.sh 盯着并在最后检查的就是这个文件（DYE SMOKE PASS）。GPU 空闲时约 2 分钟。
cd /mnt/f/OpenASH2605
exec > smoke_dye.out 2>&1
SEED="${1:-2024}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OPENASH_CE_BF16_BWD=1 OPENASH_TRITON_FUSE=1 OPENASH_FLA_BF16_IN=1 OPENASH_CE_BF16_GEMM=1
export OPENASH_TRITON_FUSE2=1 OPENASH_TRITON_FUSE3=1 OPENASH_CE_FWD_CHUNK=1024 OPENASH_CE_BWD_CHUNK=4096
ok=1
echo "== 单元测试（smoke_lean.py，LEAN_ARCH=v53dye）"
env LEAN_ARCH=v53dye LEAN_EXPECTED_PARAMS=105862877 LEAN_EXPECTED_EM=full wsl_venv/bin/python -u smoke_lean.py fused > smoke_dye_unit.out 2>&1
rc=$?
grep -v -E 'warning|include|define|note:|\^~|remark:|in file|from /|_warn_once|fastdata' smoke_dye_unit.out | tail -9
if [ $rc -ne 0 ] || ! grep -q "LEAN SMOKE PASS" smoke_dye_unit.out; then echo "   unit FAIL"; ok=0; else echo "   unit PASS"; fi
echo "== 300 步训练（train_ab --arch v53dye --init_seed $SEED；dy@80k 的数值路径）"
out=/mnt/f/OpenASH2605/_smoke_dye
rm -rf "$out"
wsl_venv/bin/python -u train_ab.py --arch v53dye --init_seed "$SEED" --steps 80000 --stop_after 300 --warmup 800 --eval_every 200 \
    --resume_every 300 --anchor_lambda 3e-6 --seq_len 384 --batch_size 32 --fused_adam --eval_lengths 1024,2048 \
    --data minimind_data/pretrain_cached_1270238_384.pt --out "$out" > smoke_dye_train.out 2>&1
rc=$?
echo "   exit=$rc | $(grep -o 'params: [0-9,]*' smoke_dye_train.out | head -1) | $(grep -o 'init_seed[^,}]*' smoke_dye_train.out | head -1)"
grep -E 'step +(1|100|200|300) \||>> val|stop_after|resume state saved|Traceback|Error' smoke_dye_train.out | tail -12
n_val=$(grep -c -E '>> val @ (1024|2048):' smoke_dye_train.out)
if [ $rc -ne 0 ] || ! grep -q 'stop_after=300 reached' smoke_dye_train.out || [ "$n_val" -lt 2 ] || [ ! -f "$out/resume_latest.pt" ] \
   || grep -q -E 'Traceback|Error' smoke_dye_train.out; then
  echo "   train SMOKE FAIL"; ok=0
else
  echo "   train SMOKE PASS（多长度验证 $n_val 行；续训存档 $(du -h "$out/resume_latest.pt" | cut -f1)）"
fi
rm -rf "$out"
if [ $ok -eq 1 ]; then echo "DYE SMOKE PASS"; else echo "DYE SMOKE FAIL"; fi
