#!/bin/bash
# ab_locked.sh (temp) - the LOCKED half of the GPU-unlock A/B: three baseline runs of the real DS40 step.
# Start it ONLY when the GPU is free (after the DA20 chain has fully finished, incl. its BPB eval).
D=/mnt/c/Users/Administrator/AppData/Local/Temp/opencode
sed -i 's/\r$//' "$D/unlock_ab.sh"
for i in 1 2 3; do
  bash "$D/unlock_ab.sh" "locked$i" 1000 || echo "locked$i FAILED rc=$?"
done
echo "locked baselines finished $(date '+%F %T')"
