# ufw_driver.ps1 - Windows-side driver for a long run on Ultra-FineWeb-zh.
#   Every 2 minutes it calls the in-WSL supervisor, which relaunches the chain when it is neither running nor finished.
#   Stops when the status file says done or failed, or after the tick limit.  -MaxMinutes bounds the run (default 30 h).
param([Parameter(Mandatory = $true)][string]$Name, [int]$MaxMinutes = 1800, [int]$SleepSec = 120)
$st = "E:\OpenASH_loom\${Name}_status.txt"
function Done { (Test-Path $st) -and ((Get-Content $st -Raw -Encoding UTF8 -ErrorAction SilentlyContinue) -match "$Name chain DONE|$Name chain FAILED") }
$deadline = (Get-Date).AddMinutes($MaxMinutes)
$tick = 0
while ((Get-Date) -lt $deadline) {
    $tick++
    if (Done) { "chain finished before tick $tick"; break }
    "tick $tick  $(Get-Date -Format 'HH:mm:ss')"
    wsl -e bash -lc "cd /mnt/f/OpenASH2605 && bash ufw_supervise.sh $Name" 2>&1 | ForEach-Object { $_ -replace '[^\x20-\x7E]', '?' } | Select-Object -Last 2
    if (Done) { "chain finished at tick $tick"; break }
    Start-Sleep -Seconds $SleepSec
}
"=== $Name status (tail) ==="
if (Test-Path $st) { Get-Content $st -Encoding UTF8 | Select-Object -Last 30 }
"=== summary ==="
$s = "E:\OpenASH_loom\${Name}_summary.out"
if (Test-Path $s) { Get-Content $s -Encoding UTF8 }
