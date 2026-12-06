#!/bin/bash
# test_default_path_lc.sh — train_ab.py / train_gdn160k.py 加了续训参数之后，默认路径对 HEAD 版逐位对照
#   （各 100 步、bs4、小数据、默认数值路径；比较日志里的步损失行）。GPU 空闲时约 3 分钟。
cd /mnt/f/OpenASH2605
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
unset OPENASH_CE_BF16_BWD OPENASH_TRITON_FUSE
T=/mnt/e/OpenASH_loom/optim_test
mkdir -p "$T"
if pgrep -f "train_ab.py|train_gdn160k.py|train_sft.py|train_grpo" > /dev/null; then echo "REFUSING: another GPU job is alive"; exit 3; fi
git show HEAD:train_ab.py > train_ab_HEAD.tmp.py
git show HEAD:train_gdn160k.py > train_gdn160k_HEAD.tmp.py
SMALL=minimind_data/pretrain_cached_30000_384.pt
for v in head new; do
  src=train_ab.py; [ $v = head ] && src=train_ab_HEAD.tmp.py
  wsl_venv/bin/python -u $src --arch v53dms --steps 100 --batch_size 4 --warmup 20 --eval_every 1000 --data $SMALL --out "$T/lc_reg_ab_$v" > "$T/lc_reg_ab_$v.log" 2>&1; echo "train_ab $v exit=$?"
  src=train_gdn160k.py; [ $v = head ] && src=train_gdn160k_HEAD.tmp.py
  wsl_venv/bin/python -u $src --steps 100 --batch_size 4 --warmup 20 --eval_every 1000 --data /mnt/f/OpenASH2605/$SMALL --out "$T/lc_reg_gdn_$v" > "$T/lc_reg_gdn_$v.log" 2>&1; echo "train_gdn $v exit=$?"
done
rm -f train_ab_HEAD.tmp.py train_gdn160k_HEAD.tmp.py
rc=0
for m in ab gdn; do
  a=$(grep -E "step +[0-9]+ \|" "$T/lc_reg_${m}_head.log" | sed -E 's/ \| [0-9]+ ms\/step//')
  b=$(grep -E "step +[0-9]+ \|" "$T/lc_reg_${m}_new.log" | sed -E 's/ \| [0-9]+ ms\/step//')
  if [ -n "$a" ] && [ "$a" = "$b" ]; then
    echo "$m: default path BITWISE IDENTICAL to HEAD ($(echo "$a" | wc -l) logged steps)"
  else
    echo "$m: DIFFERS (or missing)"; diff <(echo "$a") <(echo "$b") | head -6; rc=1
  fi
done
rm -f "$T"/lc_reg_*/model.pt
echo "DEFAULT PATH REGRESSION $([ $rc -eq 0 ] && echo PASS || echo FAIL)"
exit $rc
