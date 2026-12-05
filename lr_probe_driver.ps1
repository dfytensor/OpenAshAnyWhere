# lr_probe_driver.ps1 - Windows-side driver for the learning-rate probes: keep (re)invoking lr_probe.sh until its status file
#   says the chain is done (the CPU's machine checks tear the WSL VM down at random; lr_probe.sh is idempotent and each
#   probe resumes from its latest resume state). Logs are appended by lr_probe.sh itself.
param([int]$MaxAttempts = 40, [int]$SleepSec = 30)
$st = 'E:\OpenASH_loom\lr_probe\status.txt'
function Done { (Test-Path $st) -and ((Get-Content $st -Raw -Encoding UTF8 -ErrorAction SilentlyContinue) -match 'LR PROBE CHAIN DONE|LR PROBE CHAIN FAILED') }
for ($i = 1; $i -le $MaxAttempts; $i++) {
    if (Done) { "chain finished after $($i - 1) attempt(s)"; break }
    "attempt $i start $(Get-Date -Format 'HH:mm:ss')"
    wsl -e bash -lc 'cd /mnt/f/OpenASH2605 && bash lr_probe.sh' 2>&1 | ForEach-Object { $_ -replace '[^\x20-\x7E]', '?' } | Select-Object -Last 2
    Start-Sleep -Seconds $SleepSec
}
"=== probe status ==="
if (Test-Path $st) { Get-Content $st -Encoding UTF8 | Select-Object -Last 14 }
"=== summary (lr_probe.out) ==="
$o = 'F:\OpenASH2605\lr_probe.out'
if (Test-Path $o) { Get-Content $o -Encoding UTF8 | Where-Object { $_ -notmatch 'warning|include|define|note:|\^~|remark:|in file|from /' } | Select-Object -Last 12 } else { "(lr_probe.out not found)" }
