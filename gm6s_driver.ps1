# gm6s_driver.ps1 - Windows-side driver for the GM-6R chain (seed 2025 replication of GM-6).
param([int]$MaxTicks = 270, [int]$SleepSec = 120)
$st = 'E:\OpenASH_loom\gm6s_status.txt'
function Done { (Test-Path $st) -and ((Get-Content $st -Raw -Encoding UTF8 -ErrorAction SilentlyContinue) -match 'gm6s chain DONE|gm6s chain FAILED') }
for ($i = 1; $i -le $MaxTicks; $i++) {
    if (Done) { "chain finished before tick $i"; break }
    "tick $i  $(Get-Date -Format 'HH:mm:ss')"
    wsl -e bash -lc 'cd /mnt/f/OpenASH2605 && bash gm6s_supervise.sh' 2>&1 | ForEach-Object { $_ -replace '[^\x20-\x7E]', '?' } | Select-Object -Last 2
    if (Done) { "chain finished at tick $i"; break }
    Start-Sleep -Seconds $SleepSec
}
"=== gm6s status (tail) ==="
if (Test-Path $st) { Get-Content $st -Encoding UTF8 | Select-Object -Last 40 }
"=== verdict (fair) ==="
$v = 'F:\OpenASH2605\verdict_gm6s.out'
if (Test-Path $v) { Get-Content $v -Encoding UTF8 }
"=== verdict (gm6s extra) ==="
$ve = 'F:\OpenASH2605\verdict_gm6s_extra.out'
if (Test-Path $ve) { Get-Content $ve -Encoding UTF8 }
