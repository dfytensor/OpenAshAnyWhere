# cm3_driver.ps1 - Windows-side driver for OpenASH-SSD Phase 2 v3 (FLOP-matched Split-FFN + normalized Top-1 routing w=1, Aux-Loss-Free).
param([int]$MaxTicks = 300, [int]$SleepSec = 120)
$st = 'E:\OpenASH_loom\cm3_status.txt'
function Done { (Test-Path $st) -and ((Get-Content $st -Raw -Encoding UTF8 -ErrorAction SilentlyContinue) -match 'cm3 chain DONE|cm3 chain FAILED') }
for ($i = 1; $i -le $MaxTicks; $i++) {
    if (Done) { "chain finished before tick $i"; break }
    "tick $i  $(Get-Date -Format 'HH:mm:ss')"
    wsl -e bash -lc 'cd /mnt/f/OpenASH2605 && bash cm3_supervise.sh' 2>&1 | ForEach-Object { $_ -replace '[^\x20-\x7E]', '?' } | Select-Object -Last 2
    if (Done) { "chain finished at tick $i"; break }
    Start-Sleep -Seconds $SleepSec
}
"=== cm3 status (tail) ==="
if (Test-Path $st) { Get-Content $st -Encoding UTF8 | Select-Object -Last 40 }
"=== verdict ==="
$v = 'F:\OpenASH2605\verdict_cm_moe_v3.out'
if (Test-Path $v) { Get-Content $v -Encoding UTF8 }
