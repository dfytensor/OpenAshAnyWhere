#!/bin/bash
# run_bitwise_train_ab.sh — train_ab.py 的默认路径是否逐位不变（2026-12-08 加了 --eval_lengths 之后）：HEAD 版与新版各跑 200 步
#   （同样的命令，不带 --eval_lengths），逐位比对最终权重、优化器状态与日志。GPU 空闲时约 3 分钟。
cd /mnt/f/OpenASH2605
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
if pgrep -f "[w]sl_venv/bin/python" > /dev/null; then echo "REFUSING: another job of ours is running"; exit 3; fi
export OPENASH_CE_BF16_BWD=1 OPENASH_TRITON_FUSE=1 OPENASH_FLA_BF16_IN=1 OPENASH_CE_BF16_GEMM=1 OPENASH_TRITON_FUSE2=1 OPENASH_TRITON_FUSE3=1
export OPENASH_TRITON_FUSE4=1 OPENASH_TRITON_FUSE5=1 OPENASH_CE_FWD_CHUNK=1024 OPENASH_CE_BWD_CHUNK=4096
git show HEAD:train_ab.py > _train_ab_head.py
for v in head new; do
  rm -rf _bitwise_$v
  src=train_ab.py; [ "$v" = "head" ] && src=_train_ab_head.py
  wsl_venv/bin/python -u $src --arch v53dy --steps 160000 --stop_after 200 --warmup 800 --eval_every 200 --resume_every 200 \
      --anchor_lambda 3e-6 --seq_len 384 --batch_size 32 --fused_adam \
      --data minimind_data/pretrain_cached_1270238_384.pt --out _bitwise_$v > _bitwise_$v.out 2>&1
  echo "$v exit=$? | $(grep -c . _bitwise_$v.out) lines"
done
wsl_venv/bin/python - <<'EOF'
import torch
a = torch.load('_bitwise_head/resume_latest.pt', map_location='cpu', weights_only=True)
b = torch.load('_bitwise_new/resume_latest.pt', map_location='cpu', weights_only=True)
ma, mb = a['model'], b['model']
same = sum(1 for k in ma if torch.equal(ma[k], mb[k]))
print('模型张量：%d / %d 逐位相同' % (same, len(ma)))
oa, ob = a['opt']['state'], b['opt']['state']
so = sum(1 for i in oa if all(torch.equal(oa[i][k], ob[i][k]) for k in oa[i] if torch.is_tensor(oa[i][k])))
print('优化器状态：%d / %d 个参数的状态逐位相同 | step %s 对 %s | 采样器状态相同 %s' % (so, len(oa), a['step'], b['step'], torch.equal(a['gen_state'], b['gen_state'])))
la, lb = a['log'], b['log']
keys = ('step', 'loss', 'lr', 'anchor', 'val_loss')                  # ms_per_step 是墙钟，不参与比较
print('日志：%d 对 %d 条 | step / loss / lr / anchor / val_loss 全部相同 %s' % (
    len(la), len(lb), len(la) == len(lb) and all(x.get(k) == y.get(k) for k in keys for x, y in zip(la, lb))))
worst = max(abs(x['loss'] - y['loss']) for x, y in zip(la, lb))
print('loss 最大差 %.3e' % worst)
EOF
rm -rf _bitwise_head _bitwise_new _train_ab_head.py
