#!/bin/bash
# run_prelaunch_dye.sh (temp) - the full prelaunch for the EST run (dye = v53dye), output and real exit code written to prelaunch_dye.out.
cd /mnt/f/OpenASH2605 || exit 3
bash prelaunch_dyvar.sh dye v53dye > prelaunch_dye.out 2>&1
rc=$?
echo "=== prelaunch_dye wrapper: rc=$rc $(date '+%F %T') ===" >> prelaunch_dye.out
grep -E '!!|rc=|PASS|FAIL|resolves|WRONG|gate line|=== prelaunch|IDSHARE TESTS|DYVAR A/B' prelaunch_dye.out | cut -c1-200 | tail -n 40
exit $rc
