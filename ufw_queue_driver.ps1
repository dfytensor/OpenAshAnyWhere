# ufw_queue_driver.ps1 - Windows-side driver that runs UFW chains one after another (one GPU job at a time).
#   For each name: create the go marker, then call the in-WSL supervisor every 2 minutes until that chain is DONE or FAILED.
#   A FAILED chain stops the queue.  Usage: -Names ufw_a,ufw_b   -MaxMinutesPerRun 1200
param([Parameter(Mandatory = $true)][string[]]$Names, [int]$MaxMinutesPerRun = 1200, [int]$SleepSec = 120)
foreach ($Name in $Names) {
    $st = "E:\OpenASH_loom\${Name}_status.txt"
    if (Test-Path $st) { Remove-Item $st -Force }
    $up = $Name.ToUpper()
    Set-Content -Path "E:\OpenASH_loom\${up}_GO" -Value ("go " + (Get-Date -Format 'yyyy-MM-dd HH:mm:ss')) -Encoding UTF8
    "=== $Name : go marker set $(Get-Date -Format 'HH:mm:ss') ==="
    $deadline = (Get-Date).AddMinutes($MaxMinutesPerRun)
    $tick = 0
    $text = ''
    while ((Get-Date) -lt $deadline) {
        $tick++
        $text = if (Test-Path $st) { Get-Content $st -Raw -Encoding UTF8 -ErrorAction SilentlyContinue } else { '' }
        if ($text -match "$Name chain DONE") { break }
        if ($text -match "$Name chain FAILED") { break }
        "tick $tick  $(Get-Date -Format 'HH:mm:ss')"
        wsl -e bash -lc "cd /mnt/f/OpenASH2605 && bash ufw_supervise.sh $Name" 2>&1 | ForEach-Object { $_ -replace '[^\x20-\x7E]', '?' } | Select-Object -Last 2
        Start-Sleep -Seconds $SleepSec
    }
    "=== $Name status (tail) $(Get-Date -Format 'HH:mm:ss') ==="
    if (Test-Path $st) { Get-Content $st -Encoding UTF8 | Select-Object -Last 30 }
    "=== $Name summary ==="
    $s = "E:\OpenASH_loom\${Name}_summary.out"
    if (Test-Path $s) { Get-Content $s -Encoding UTF8 }
    "=== $Name BPB ==="
    $b = "E:\OpenASH_loom\${Name}_bpb.out"
    if (Test-Path $b) { Get-Content $b -Encoding UTF8 }
    if ($text -match "$Name chain FAILED") { "QUEUE STOPPED: $Name failed"; break }
    if ($text -notmatch "$Name chain DONE") { "QUEUE STOPPED: $Name did not finish within $MaxMinutesPerRun minutes"; break }
}
"=== queue end $(Get-Date -Format 'HH:mm:ss') ==="
