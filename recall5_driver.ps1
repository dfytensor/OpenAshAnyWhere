# recall5_driver.ps1 - Windows-side driver for the RECALL-5 chain. Every 5 minutes it calls the in-WSL supervisor, which
#   relaunches chain_recall5.sh (resuming from the latest resume state) when the chain is neither running nor finished: the CPU's
#   machine checks can tear the WSL VM down at random. Stops when the status file says the chain is done or failed.
param([int]$MaxTicks = 260, [int]$SleepSec = 300)
$st = 'E:\OpenASH_loom\recall5_status.txt'
function Done { (Test-Path $st) -and ((Get-Content $st -Raw -Encoding UTF8 -ErrorAction SilentlyContinue) -match 'recall5 chain DONE|recall5 chain FAILED') }
for ($i = 1; $i -le $MaxTicks; $i++) {
    if (Done) { "chain finished before tick $i"; break }
    "tick $i  $(Get-Date -Format 'HH:mm:ss')"
    wsl -e bash -lc 'cd /mnt/f/OpenASH2605 && bash recall5_supervise.sh' 2>&1 | ForEach-Object { $_ -replace '[^\x20-\x7E]', '?' } | Select-Object -Last 2
    if (Done) { "chain finished at tick $i"; break }
    Start-Sleep -Seconds $SleepSec
}
"=== recall5 status (tail) ==="
if (Test-Path $st) { Get-Content $st -Encoding UTF8 | Select-Object -Last 40 }
"=== verdict ==="
$v = 'F:\OpenASH2605\verdict_recall5.out'
if (Test-Path $v) { Get-Content $v -Encoding UTF8 | Select-Object -Last 70 }
