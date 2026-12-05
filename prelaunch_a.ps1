# prelaunch_a.ps1 - Windows-side driver: keep re-invoking the WSL-side prelaunch_a.sh until both done-markers exist (the CPU's
#   machine checks tear the WSL VM down at random; whatever was running dies, so the retry loop has to live on the Windows side).
param([int]$MaxAttempts = 8, [int]$SleepSec = 20)
Set-Location 'F:\OpenASH2605'
$done1 = 'F:\OpenASH2605\optim_test_summary.out'; $mark1 = 'OPTIM INTEGRATION TEST DONE'
$done2 = 'F:\OpenASH2605\profile_leaf.out';       $mark2 = 'PROFILE LEAF DONE'
function Has($f, $m) { (Test-Path $f) -and ((Get-Content $f -Raw -Encoding UTF8 -ErrorAction SilentlyContinue) -match [regex]::Escape($m)) }
for ($i = 1; $i -le $MaxAttempts; $i++) {
    if ((Has $done1 $mark1) -and (Has $done2 $mark2)) { "all done after $($i - 1) attempt(s)"; break }
    "attempt $i start $(Get-Date -Format 'HH:mm:ss')"
    wsl -e bash -lc 'cd /mnt/f/OpenASH2605 && bash prelaunch_a.sh' 2>&1 | ForEach-Object { $_ -replace '[^\x20-\x7E]', '?' } | Select-Object -Last 3
    "attempt $i end   $(Get-Date -Format 'HH:mm:ss')"
    Start-Sleep -Seconds $SleepSec
}
"=== integration summary ==="
if (Has $done1 $mark1) { Get-Content $done1 -Encoding UTF8 | Where-Object { $_ -notmatch 'warning|include|define|note:|\^~|remark:|in file|from /|_warn_once' } }
else { "(not done)" }
