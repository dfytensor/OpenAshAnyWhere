# nope_driver.ps1 - Windows-side driver for the NOPE-1 chain (dmk without the input-level position embedding vs dmk, 80k steps
#   each, same numerics path, same span and seed; then the official bench, an L=2048 per-position probe and the verdict).
#   Every 2 minutes it calls the in-WSL supervisor, which relaunches chain_nope.sh when the chain is neither running nor
#   finished. Stops when the status file says done or failed, or after the tick limit.
#   Do not kill this process while the chain is running; let it run to its tick limit or to completion.
#   The chain needs about 11 hours (two 80k runs at ~227 ms per step + bench); 400 ticks x 2 min = 13.3 h.
param([int]$MaxTicks = 400, [int]$SleepSec = 120)
$st = 'E:\OpenASH_loom\nope_status.txt'
function Done { (Test-Path $st) -and ((Get-Content $st -Raw -Encoding UTF8 -ErrorAction SilentlyContinue) -match 'nope chain DONE|nope chain FAILED') }
for ($i = 1; $i -le $MaxTicks; $i++) {
    if (Done) { "chain finished before tick $i"; break }
    "tick $i  $(Get-Date -Format 'HH:mm:ss')"
    wsl -e bash -lc 'cd /mnt/f/OpenASH2605 && bash nope_supervise.sh' 2>&1 | ForEach-Object { $_ -replace '[^\x20-\x7E]', '?' } | Select-Object -Last 2
    if (Done) { "chain finished at tick $i"; break }
    Start-Sleep -Seconds $SleepSec
}
"=== nope status (tail) ==="
if (Test-Path $st) { Get-Content $st -Encoding UTF8 | Select-Object -Last 40 }
"=== verdict ==="
$v = 'F:\OpenASH2605\verdict_nope.out'
if (Test-Path $v) { Get-Content $v -Encoding UTF8 }
