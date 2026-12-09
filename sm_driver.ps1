# sm_driver.ps1 - Windows-side driver for the SM-1 chain (dz = dy with a GDN-scale side memory, at 80k steps vs the existing dy@80k, with a shrink-FFN-only
#   control arm that runs only if dz does not beat dy by 2%;
#   then the official bench, an L=2048 per-position probe and the verdict).
#   Every 2 minutes it calls the in-WSL supervisor, which relaunches chain_lean.sh when the chain is neither running nor
#   finished. Stops when the status file says done or failed, or after the tick limit.
#   Do not kill this process while the chain is running; let it run to its tick limit or to completion.
#   The chain needs up to about 7 hours (dz at about 165 ms per step for 80k steps, plus the control arm at about 126 ms, plus bench); 270 ticks x 2 min = 9 h.
param([int]$MaxTicks = 270, [int]$SleepSec = 120)
$st = 'E:\OpenASH_loom\sm_status.txt'
function Done { (Test-Path $st) -and ((Get-Content $st -Raw -Encoding UTF8 -ErrorAction SilentlyContinue) -match 'sm chain DONE|sm chain FAILED') }
for ($i = 1; $i -le $MaxTicks; $i++) {
    if (Done) { "chain finished before tick $i"; break }
    "tick $i  $(Get-Date -Format 'HH:mm:ss')"
    wsl -e bash -lc 'cd /mnt/f/OpenASH2605 && bash sm_supervise.sh' 2>&1 | ForEach-Object { $_ -replace '[^\x20-\x7E]', '?' } | Select-Object -Last 2
    if (Done) { "chain finished at tick $i"; break }
    Start-Sleep -Seconds $SleepSec
}
"=== sm status (tail) ==="
if (Test-Path $st) { Get-Content $st -Encoding UTF8 | Select-Object -Last 40 }
"=== verdict ==="
$v = 'F:\OpenASH2605\verdict_sm.out'
if (Test-Path $v) { Get-Content $v -Encoding UTF8 }
