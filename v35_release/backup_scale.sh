#!/bin/bash
# backup_scale.sh — SCALE-终局四个关键 checkpoint 复制到 E: 的备份目录
#   注意：这是同一块盘上的副本，只能防误删；异盘或远端同步仍需用户完成
B=/mnt/e/OpenASH_ckpt_backup_20261126
R=/mnt/e/OpenASH_loom
mkdir -p $B/scale4
cp $R/full_v53dms_160k/model.pt $B/scale4/full_v53dms_160k_model.pt
cp $R/full_gdn_320k/model.pt $B/scale4/full_gdn_320k_model.pt
cp $R/full_v53dms_120k/model.pt $B/scale4/full_v53dms_120k_model.pt
cp $R/full_gdn_240k/model.pt $B/scale4/full_gdn_240k_model.pt
cp $R/full_v53dms_160k/train_log.json $B/scale4/full_v53dms_160k_train_log.json
cp $R/full_gdn_320k/train_log.json $B/scale4/full_gdn_320k_train_log.json
ls -la $B/scale4 | tail -n +2 | cut -c1-120
echo "E: $(df -h /mnt/e | tail -1 | awk '{print $4 " free (" $5 " used)"}')"
