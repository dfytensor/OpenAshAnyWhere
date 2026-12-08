# gm2_driver.ps1 - Windows-side driver for the GM-2 chain (gm2 = GM-1 with the MEM readout normalised the way OpenASH does, with the same
#   protocol as the fair-recipe GDN arm: batch 32, the same data order, 160k steps; then the official bench, the L=2048 per-position probe and the verdict).
#   Every 2 minutes it calls the in-WSL supervisor, which relaunches chain_fair.sh when the chain is neither running nor finished.
#   Stops when the status file says done or failed, or after the tick limit.
#   Do not kill this process while the chain is running; let it run to its tick limit or to completion.
#   The chain needs about 6.5 hours (one 160k run at about 139 ms per step + smoke and bench); 270 ticks x 2 min = 9 h.
param([int]$MaxTicks = 270, [int]$SleepSec = 120)
$st = 'E:\OpenASH_loom\gm2_status.txt'
function Done { (Test-Path $st) -and ((Get-Content $st -Raw -Encoding UTF8 -ErrorAction SilentlyContinue) -match 'gm2 chain DONE|gm2 chain FAILED') }
for ($i = 1; $i -le $MaxTicks; $i++) {
    if (Done) { "chain finished before tick $i"; break }
    "tick $i  $(Get-Date -Format 'HH:mm:ss')"
    wsl -e bash -lc 'cd /mnt/f/OpenASH2605 && bash gm2_supervise.sh' 2>&1 | ForEach-Object { $_ -replace '[^\x20-\x7E]', '?' } | Select-Object -Last 2
    if (Done) { "chain finished at tick $i"; break }
    Start-Sleep -Seconds $SleepSec
}
"=== gm2 status (tail) ==="
if (Test-Path $st) { Get-Content $st -Encoding UTF8 | Select-Object -Last 40 }
"=== verdict ==="
$v = 'F:\OpenASH2605\verdict_gm2.out'
if (Test-Path $v) { Get-Content $v -Encoding UTF8 }
