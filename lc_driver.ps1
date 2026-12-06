# lc_driver.ps1 - Windows-side driver for the LC-1 chain (long-context continuation for dmk@160k and GDN@320k).
#   Every 2 minutes it calls the in-WSL supervisor, which relaunches chain_lc.sh when the chain is neither running nor
#   finished (dmk resumes from its latest resume state; GDN restarts from scratch). Stops when the status file says the
#   chain is done or failed. Never kill this process while the chain is running (2026-12-05 17:44: force-killing the driver
#   was followed by the VM shutting down with the chain inside it); let it run to its tick limit or to completion.
param([int]$MaxTicks = 150, [int]$SleepSec = 120)
$st = 'E:\OpenASH_loom\lc_status.txt'
function Done { (Test-Path $st) -and ((Get-Content $st -Raw -Encoding UTF8 -ErrorAction SilentlyContinue) -match 'lc chain DONE|lc chain FAILED') }
for ($i = 1; $i -le $MaxTicks; $i++) {
    if (Done) { "chain finished before tick $i"; break }
    "tick $i  $(Get-Date -Format 'HH:mm:ss')"
    wsl -e bash -lc 'cd /mnt/f/OpenASH2605 && bash lc_supervise.sh' 2>&1 | ForEach-Object { $_ -replace '[^\x20-\x7E]', '?' } | Select-Object -Last 2
    if (Done) { "chain finished at tick $i"; break }
    Start-Sleep -Seconds $SleepSec
}
"=== lc status (tail) ==="
if (Test-Path $st) { Get-Content $st -Encoding UTF8 | Select-Object -Last 40 }
"=== verdict ==="
$v = 'F:\OpenASH2605\verdict_lc.out'
if (Test-Path $v) { Get-Content $v -Encoding UTF8 | Select-Object -Last 70 }
