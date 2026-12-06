# lc_ctrl2_driver.ps1 - Windows-side driver for the LC-C2 control chain (GDN@320k continued at window 384 with its original
#   batch size 16, same recipe as LC-C otherwise). Every 2 minutes it calls the in-WSL supervisor, which relaunches
#   chain_lc_ctrl2.sh when the chain is neither running nor finished. Stops when the status file says done or failed.
#   Do not kill this process while the chain is running; let it run to its tick limit or to completion.
param([int]$MaxTicks = 45, [int]$SleepSec = 120)
$st = 'E:\OpenASH_loom\lc_ctrl2_status.txt'
function Done { (Test-Path $st) -and ((Get-Content $st -Raw -Encoding UTF8 -ErrorAction SilentlyContinue) -match 'lc-ctrl2 chain DONE|lc-ctrl2 chain FAILED') }
for ($i = 1; $i -le $MaxTicks; $i++) {
    if (Done) { "chain finished before tick $i"; break }
    "tick $i  $(Get-Date -Format 'HH:mm:ss')"
    wsl -e bash -lc 'cd /mnt/f/OpenASH2605 && bash lc_ctrl2_supervise.sh' 2>&1 | ForEach-Object { $_ -replace '[^\x20-\x7E]', '?' } | Select-Object -Last 2
    if (Done) { "chain finished at tick $i"; break }
    Start-Sleep -Seconds $SleepSec
}
"=== lc-ctrl2 status (tail) ==="
if (Test-Path $st) { Get-Content $st -Encoding UTF8 | Select-Object -Last 20 }
"=== summary ==="
$v = 'F:\OpenASH2605\compare_lc2.out'
if (Test-Path $v) { Get-Content $v -Encoding UTF8 | Select-Object -Last 40 }
