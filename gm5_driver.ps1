# gm5_driver.ps1 - Windows-side driver for the GM-5 chain (gm5 = GDN backbone + tagged dual 2g+3g EST, no linear MEM bypass; 160k steps paired with fair GDN).
#   Every 2 minutes it calls the in-WSL supervisor, which relaunches chain_gm5.sh when the chain is neither running nor finished.
#   The chain needs about 6-6.5 hours (160k steps at ~133-140 ms/step + smoke and bench); 270 ticks x 2 min = 9 h.
param([int]$MaxTicks = 270, [int]$SleepSec = 120)
$st = 'E:\OpenASH_loom\gm5_status.txt'
function Done { (Test-Path $st) -and ((Get-Content $st -Raw -Encoding UTF8 -ErrorAction SilentlyContinue) -match 'gm5 chain DONE|gm5 chain FAILED') }
for ($i = 1; $i -le $MaxTicks; $i++) {
    if (Done) { "chain finished before tick $i"; break }
    "tick $i  $(Get-Date -Format 'HH:mm:ss')"
    wsl -e bash -lc 'cd /mnt/f/OpenASH2605 && bash gm5_supervise.sh' 2>&1 | ForEach-Object { $_ -replace '[^\x20-\x7E]', '?' } | Select-Object -Last 2
    if (Done) { "chain finished at tick $i"; break }
    Start-Sleep -Seconds $SleepSec
}
"=== gm5 status (tail) ==="
if (Test-Path $st) { Get-Content $st -Encoding UTF8 | Select-Object -Last 40 }
"=== verdict (fair) ==="
$v = 'F:\OpenASH2605\verdict_gm5.out'
if (Test-Path $v) { Get-Content $v -Encoding UTF8 }
"=== verdict (gm5 extra) ==="
$ve = 'F:\OpenASH2605\verdict_gm5_extra.out'
if (Test-Path $ve) { Get-Content $ve -Encoding UTF8 }
