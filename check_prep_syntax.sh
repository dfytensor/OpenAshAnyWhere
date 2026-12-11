#!/bin/bash
# check_prep_syntax.sh — 语法检查（不执行、不占 GPU）：dyR 链运行期间准备好的、链结束后才执行的脚本。
cd /mnt/f/OpenASH2605 || exit 1
rc=0
for f in add_idshare.py regress_idshare.py test_idshare.py diag_gm_share.py; do
  if wsl_venv/bin/python -m py_compile "$f"; then echo "compiles: $f"; else echo "COMPILE ERROR: $f"; rc=1; fi
done
for f in run_idshare_tests.sh run_diag_gm_share.sh; do
  if bash -n "$f"; then echo "syntax ok: $f"; else echo "SYNTAX ERROR: $f"; rc=1; fi
  if grep -q $'\r' "$f"; then echo "   !! CRLF line endings: $f"; rc=1; fi
done
echo "prepared-script check rc=$rc"
exit $rc
