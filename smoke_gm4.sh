#!/bin/bash
# smoke_gm4.sh — GM-4（arch gdnm4 = gdnm3 + MEM 键里身份段的能量占比 0.35）的冒烟：单元测试 + 300 步训练（含三个长度的验证与续训存档）。
#   本脚本的全部输出（含结论）写 smoke_gm4.out——chain_gm4.sh 盯着并在最后检查的就是这个文件。GPU 空闲时约 4 分钟。
cd /mnt/f/OpenASH2605
exec > smoke_gm4.out 2>&1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OPENASH_CE_BF16_BWD=1 OPENASH_TRITON_FUSE=1 OPENASH_FLA_BF16_IN=1 OPENASH_CE_BF16_GEMM=1 OPENASH_TRITON_FUSE2=1 OPENASH_TRITON_FUSE3=1
export OPENASH_TRITON_FUSE4=1 OPENASH_TRITON_FUSE5=1 OPENASH_CE_FWD_CHUNK=1024 OPENASH_CE_BWD_CHUNK=4096
ok=1
echo "== 单元测试（test_gdn_mem.py）"
GDNM_VARIANT=gdnm4 wsl_venv/bin/python -u test_gdn_mem.py > test_gdn_mem4.out 2>&1
rc=$?
grep -v -E 'warning|include|define|note:|\^~|remark:|in file|from /|_warn_once' test_gdn_mem4.out | tail -8
if [ $rc -ne 0 ] || ! grep -q "GDN MEM TEST PASS" test_gdn_mem4.out; then echo "   unit FAIL"; ok=0; else echo "   unit PASS"; fi
echo "== 300 步训练（train_ab --arch gdnm4）"
out=/mnt/f/OpenASH2605/_smoke_gm4
rm -rf "$out"
wsl_venv/bin/python -u train_ab.py --arch gdnm4 --steps 160000 --stop_after 300 --warmup 800 --eval_every 200 \
    --resume_every 300 --anchor_lambda 0 --seq_len 384 --batch_size 32 --fused_adam --eval_lengths 1024,2048 \
    --data minimind_data/pretrain_cached_1270238_384.pt --out "$out" > smoke_gm4_train.out 2>&1
rc=$?
echo "   exit=$rc | $(grep -o 'params: [0-9,]*' smoke_gm4_train.out | head -1)"
grep -E 'step +(1|100|200|300) \||>> val|stop_after|resume state saved|Traceback|Error' smoke_gm4_train.out | tail -12
n_val=$(grep -c -E '>> val @ (1024|2048):' smoke_gm4_train.out)
if [ $rc -ne 0 ] || ! grep -q 'stop_after=300 reached' smoke_gm4_train.out || [ "$n_val" -lt 2 ] || [ ! -f "$out/resume_latest.pt" ] \
   || grep -q -E 'Traceback|Error' smoke_gm4_train.out; then
  echo "   train SMOKE FAIL"; ok=0
else
  echo "   train SMOKE PASS（多长度验证 $n_val 行；续训存档 $(du -h "$out/resume_latest.pt" | cut -f1)）"
fi
rm -rf "$out"
if [ $ok -eq 1 ]; then echo "GM4 SMOKE PASS"; else echo "GM4 SMOKE FAIL"; fi
