# lean2_driver.ps1 - Windows-side driver for the LEAN-2 chain (dy = dx with a full-rank input embedding, at 80k steps vs the existing dmn@80k and dx@80k;
#   then the official bench, an L=2048 per-position probe and the verdict).
#   Every 2 minutes it calls the in-WSL supervisor, which relaunches chain_lean.sh when the chain is neither running nor
#   finished. Stops when the status file says done or failed, or after the tick limit.
#   Do not kill this process while the chain is running; let it run to its tick limit or to completion.
#   The chain needs about 5 hours (one 80k run at about 160-190 ms per step + bench); 330 ticks x 2 min = 11 h.
param([int]$MaxTicks = 330, [int]$SleepSec = 120)
$st = 'E:\OpenASH_loom\lean2_status.txt'
function Done { (Test-Path $st) -and ((Get-Content $st -Raw -Encoding UTF8 -ErrorAction SilentlyContinue) -match 'lean2 chain DONE|lean2 chain FAILED') }
for ($i = 1; $i -le $MaxTicks; $i++) {
    if (Done) { "chain finished before tick $i"; break }
    "tick $i  $(Get-Date -Format 'HH:mm:ss')"
    wsl -e bash -lc 'cd /mnt/f/OpenASH2605 && bash lean2_supervise.sh' 2>&1 | ForEach-Object { $_ -replace '[^\x20-\x7E]', '?' } | Select-Object -Last 2
    if (Done) { "chain finished at tick $i"; break }
    Start-Sleep -Seconds $SleepSec
}
"=== lean2 status (tail) ==="
if (Test-Path $st) { Get-Content $st -Encoding UTF8 | Select-Object -Last 40 }
"=== verdict ==="
$v = 'F:\OpenASH2605\verdict_lean2.out'
if (Test-Path $v) { Get-Content $v -Encoding UTF8 }
