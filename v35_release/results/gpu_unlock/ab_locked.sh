#!/bin/bash
# ab_locked.sh (temp) - the LOCKED half of the GPU-unlock A/B: a direct tensor-throughput probe, then three baseline
# runs of the real DS40 step. Start it ONLY when the GPU is free (after the DA20 chain has fully finished, incl. its BPB eval).
D=/mnt/c/Users/Administrator/AppData/Local/Temp/opencode
sed -i 's/\r$//' "$D/unlock_ab.sh" "$D/gemm_bench.py"
mkdir -p /mnt/f/nvuu_kit/ab
/mnt/f/OpenASH2605/wsl_venv/bin/python "$D/gemm_bench.py" locked || echo "gemm_bench failed rc=$?"
for i in 1 2 3; do
  bash "$D/unlock_ab.sh" "locked$i" 1000 || echo "locked$i FAILED rc=$?"
done
echo "locked baselines finished $(date '+%F %T')"
