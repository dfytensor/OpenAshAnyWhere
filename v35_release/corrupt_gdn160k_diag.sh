#!/bin/bash
# corrupt_gdn160k_diag.sh — GDN@160k 权重损坏的范围排查：全盘 checkpoint CRC 扫描（F: 与 E:）+ 找 full_gdn_160k 的其它副本
cd /mnt/f/OpenASH2605
echo "=== full_gdn_160k/model.pt ==="
ls -la --time-style=full-iso full_gdn_160k/ | cut -c1-120
echo "=== other copies named full_gdn_160k (F: repo, E: backup, E: loom) ==="
for d in /mnt/f/OpenASH2605 /mnt/e/OpenASH_ckpt_backup_20261126 /mnt/e/OpenASH_loom /mnt/e/OpenASH_ckpt_backup_20261126/scale4; do
  [ -d "$d" ] && find "$d" -maxdepth 3 -type f -path "*gdn_160k*" 2>/dev/null | head -8
done
echo "=== backup dir listing (top level) ==="
ls /mnt/e/OpenASH_ckpt_backup_20261126/ 2>/dev/null | head -30
echo "=== ckpt_guard API ==="
grep -n "^def \|^class " ckpt_guard.py | head -12
echo "=== scan_integrity.py usage ==="
head -20 scan_integrity.py
