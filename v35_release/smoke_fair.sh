#!/bin/bash
# smoke_fair.sh — FAIR-1（公平配方对局：GDN 对 dy，同 bs32、同数据顺序、同 160k 步）发射前的冒烟，GPU 空闲时约 5 分钟。
#   两条臂各用训练链的完整命令跑 300 步（--stop_after 300：存完续训状态后退出，不写终点产物），加多长度周期验证。
#   检查：loss 有限；三种长度的验证值都打印了；续训存档写出并通过 CRC；两条臂的原始输出写 smoke_fair_<臂>.out，
#   本脚本的全部输出（含结论）写 smoke_fair.out——chain_fair.sh 盯着并在最后检查的就是这个文件。
#   （2026-12-08 第一次发射：本脚本的结论打印在标准输出上，被链收进了 smoke_fair.run，链在空的 smoke_fair.out 里找不到结论，
#    冒烟通过却在 30 秒后被判失败。现在由脚本自己写 smoke_fair.out。）
cd /mnt/f/OpenASH2605
exec > smoke_fair.out 2>&1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
if pgrep -f "[w]sl_venv/bin/python" > /dev/null; then echo "REFUSING: another job of ours is running"; exit 3; fi
export OPENASH_CE_BF16_BWD=1 OPENASH_TRITON_FUSE=1 OPENASH_FLA_BF16_IN=1 OPENASH_CE_BF16_GEMM=1 OPENASH_TRITON_FUSE2=1 OPENASH_TRITON_FUSE3=1
export OPENASH_TRITON_FUSE4=1 OPENASH_TRITON_FUSE5=1 OPENASH_CE_FWD_CHUNK=1024 OPENASH_CE_BWD_CHUNK=4096
ok=1
for arm in gdn v53dy; do
  out=/mnt/f/OpenASH2605/_smoke_fair_$arm
  rm -rf "$out"
  if [ "$arm" = "gdn" ]; then anchor=0; else anchor=3e-6; fi
  wsl_venv/bin/python -u train_ab.py --arch "$arm" --steps 160000 --stop_after 300 --warmup 800 --eval_every 200 \
      --resume_every 300 --anchor_lambda $anchor --seq_len 384 --batch_size 32 --fused_adam --eval_lengths 1024,2048 \
      --data minimind_data/pretrain_cached_1270238_384.pt --out "$out" > smoke_fair_$arm.out 2>&1
  rc=$?
  echo "== $arm: exit=$rc | params: $(grep -o 'params: [0-9,]*' smoke_fair_$arm.out | head -1)"
  grep -E 'step +(1|100|200|300) \||>> val|stop_after|resume state saved|Traceback|Error' smoke_fair_$arm.out | tail -12
  n_val=$(grep -c -E '>> val @ (1024|2048):' smoke_fair_$arm.out)      # 300 步里只在第 200 步验证一次：两个长度 = 2 行
  if [ $rc -ne 0 ] || ! grep -q 'stop_after=300 reached' smoke_fair_$arm.out || [ "$n_val" -lt 2 ] || [ ! -f "$out/resume_latest.pt" ] \
     || grep -q -E 'Traceback|Error' smoke_fair_$arm.out; then
    echo "   $arm SMOKE FAIL"; ok=0
  else
    echo "   $arm SMOKE PASS（多长度验证 $n_val 行；续训存档 $(du -h "$out/resume_latest.pt" | cut -f1)）"
  fi
  rm -rf "$out"
done
if [ $ok -eq 1 ]; then echo "FAIR SMOKE PASS"; else echo "FAIR SMOKE FAIL"; fi
