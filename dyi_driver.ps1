# dyi_driver.ps1 - Windows-side driver for the dyi chain (dyi = dy with the identity segment of the MEM keys holding half of the key energy; the same initial weights as dy@80k; 80k steps;
#   then the official bench, an L=2048 per-position probe and the verdict).
#   Every 2 minutes it calls the in-WSL supervisor, which relaunches chain_dyi.sh when the chain is neither running nor
#   finished. Stops when the status file says done or failed, or after the tick limit.
#   Do not kill this process while the chain is running; let it run to its tick limit or to completion.
#   The chain needs about 4.5 hours (one 80k run at about 125-160 ms per step + smoke and bench); 240 ticks x 2 min = 8 h.
param([int]$MaxTicks = 240, [int]$SleepSec = 120)
$st = 'E:\OpenASH_loom\dyi_status.txt'
function Done { (Test-Path $st) -and ((Get-Content $st -Raw -Encoding UTF8 -ErrorAction SilentlyContinue) -match 'dyi chain DONE|dyi chain FAILED') }
for ($i = 1; $i -le $MaxTicks; $i++) {
    if (Done) { "chain finished before tick $i"; break }
    "tick $i  $(Get-Date -Format 'HH:mm:ss')"
    wsl -e bash -lc 'cd /mnt/f/OpenASH2605 && bash dyi_supervise.sh' 2>&1 | ForEach-Object { $_ -replace '[^\x20-\x7E]', '?' } | Select-Object -Last 2
    if (Done) { "chain finished at tick $i"; break }
    Start-Sleep -Seconds $SleepSec
}
"=== dyi status (tail) ==="
if (Test-Path $st) { Get-Content $st -Encoding UTF8 | Select-Object -Last 40 }
"=== verdict ==="
$v = 'F:\OpenASH2605\verdict_dyi.out'
if (Test-Path $v) { Get-Content $v -Encoding UTF8 }
