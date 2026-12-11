# wait_foreground.ps1 - a FOREGROUND wait that returns (and so wakes the assistant) when one of these happens:
#   1) the status file says the chain is DONE or FAILED;
#   2) the training log has been silent for StallMinutes while the chain is in its training phase (stall, or the chain was killed);
#   3) the time slice of MaxMinutes is over.
# Why foreground: a restart of the OpenCode service cancels background commands without waking the assistant (2026-12-11 21:05: 82 minutes
# lost), but it does resume the assistant with "continue from where you left off" when a foreground command was running (22:36). So the
# assistant waits in the foreground and relaunches the chain as soon as it is resumed.
# Usage: powershell -NoProfile -ExecutionPolicy Bypass -File wait_foreground.ps1 -Name gm4 -Log E:\OpenASH_loom\full_gdnm4_160k_wsl.log -MaxMinutes 100
param([string]$Name = 'gm4', [string]$Log = '', [int]$MaxMinutes = 100, [int]$PollSec = 60, [int]$StallMinutes = 25)
$st = "E:\OpenASH_loom\${Name}_status.txt"
$t0 = Get-Date
$deadline = $t0.AddMinutes($MaxMinutes)
function Text { if (Test-Path $st) { Get-Content $st -Raw -Encoding UTF8 -ErrorAction SilentlyContinue } else { '' } }
$reason = 'time slice over'
while ((Get-Date) -lt $deadline) {
    $t = Text
    if ($t -match "$Name chain DONE|$Name chain FAILED") { $reason = 'chain finished'; break }
    if ($Log -and (Test-Path $Log)) {
        $phase = ($t -split "`n" | Where-Object { $_ -match 'attempt \d+ (start|exit)|done \(attempt|KILLED|stopped by' } | Select-Object -Last 1)
        if ($phase -match 'attempt \d+ start') {
            $age = ((Get-Date) - (Get-Item $Log).LastWriteTime).TotalMinutes
            if ($age -gt $StallMinutes) { $reason = ('training log silent for {0:N0} minutes' -f $age); break }
        }
    } elseif ($Log -and -not (Test-Path $Log) -and $t -match 'attempt \d+ start' -and ((Get-Date) - $t0).TotalMinutes -gt 5) {
        $reason = 'training started but the log never appeared'; break
    }
    Start-Sleep -Seconds $PollSec
}
"=== wait_foreground ($Name): $reason | waited $([int]((Get-Date) - $t0).TotalMinutes) min | now $(Get-Date -Format 'HH:mm:ss') ==="
if (Test-Path $st) { Get-Content $st -Encoding UTF8 | Select-Object -Last 7 }
if ($Log -and (Test-Path $Log)) {
    "log mtime: $((Get-Item $Log).LastWriteTime.ToString('HH:mm:ss'))"
    Select-String -Path $Log -Pattern 'step +[0-9]+ \|' | Select-Object -Last 1 | ForEach-Object { $_.Line }
}
