# fair_driver.ps1 - Windows-side driver for the FAIR-1 chain (fair-recipe match: the official FLA GDN vs the OpenASH side, both with
#   train_ab at batch 32, the same data order and 160k steps; then the official bench, the L=2048 per-position probe and the verdict).
#   Every 2 minutes it calls the in-WSL supervisor, which relaunches chain_fair.sh when the chain is neither running nor finished.
#   Stops when the status file says done or failed, or after the tick limit.
#   Do not kill this process while the chain is running; let it run to its tick limit or to completion.
#   The chain needs about 11.5 hours (two 160k runs at about 124 ms per step + smoke and bench); 390 ticks x 2 min = 13 h.
param([int]$MaxTicks = 390, [int]$SleepSec = 120)
$st = 'E:\OpenASH_loom\fair_status.txt'
function Done { (Test-Path $st) -and ((Get-Content $st -Raw -Encoding UTF8 -ErrorAction SilentlyContinue) -match 'fair chain DONE|fair chain FAILED') }
for ($i = 1; $i -le $MaxTicks; $i++) {
    if (Done) { "chain finished before tick $i"; break }
    "tick $i  $(Get-Date -Format 'HH:mm:ss')"
    wsl -e bash -lc 'cd /mnt/f/OpenASH2605 && bash fair_supervise.sh' 2>&1 | ForEach-Object { $_ -replace '[^\x20-\x7E]', '?' } | Select-Object -Last 2
    if (Done) { "chain finished at tick $i"; break }
    Start-Sleep -Seconds $SleepSec
}
"=== fair status (tail) ==="
if (Test-Path $st) { Get-Content $st -Encoding UTF8 | Select-Object -Last 40 }
"=== verdict ==="
$v = 'F:\OpenASH2605\verdict_fair.out'
if (Test-Path $v) { Get-Content $v -Encoding UTF8 }
