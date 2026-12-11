#!/bin/bash
# check_dys_syntax.sh — 语法检查（不执行）：dyR 的全部脚本。
cd /mnt/f/OpenASH2605 || exit 1
rc=0
for f in chain_dys.sh smoke_dys.sh smoke_dys_ref8.sh run_dys_bench.sh dys_supervise.sh prelaunch_dys.sh prelaunch_dys_recheck.sh \
         run_diag_gdn_mem_fast3.sh run_test_gdn_mem_fast.sh; do
  if bash -n "$f"; then echo "syntax ok: $f"; else echo "SYNTAX ERROR: $f"; rc=1; fi
  if grep -q $'\r' "$f"; then echo "   !! CRLF line endings: $f"; rc=1; fi
done
for f in gen_dys.py verdict_dys.py diag_gdn_mem_fast3.py test_gdn_mem_fast.py bench_longrange.py; do
  if wsl_venv/bin/python -m py_compile "$f"; then echo "compiles: $f"; else echo "COMPILE ERROR: $f"; rc=1; fi
done
echo "syntax check rc=$rc"
exit $rc
