# wait_gm4.ps1 - waits for the GM-4 chain to finish (status file says DONE or FAILED), then prints the status tail and both verdicts.
#   Used only to get a completion notification; it does not touch the chain.
$st = 'E:\OpenASH_loom\gm4_status.txt'
$deadline = (Get-Date).AddHours(9.5)
while ((Get-Date) -lt $deadline) {
    if ((Test-Path $st) -and ((Get-Content $st -Raw -Encoding UTF8 -ErrorAction SilentlyContinue) -match 'gm4 chain DONE|gm4 chain FAILED')) { break }
    Start-Sleep -Seconds 300
}
"=== gm4 status (tail) ==="
if (Test-Path $st) { Get-Content $st -Encoding UTF8 | Select-Object -Last 45 }
"=== verdict_gm4_extra.out ==="
$x = 'F:\OpenASH2605\verdict_gm4_extra.out'
if (Test-Path $x) { Get-Content $x -Encoding UTF8 }
"=== verdict_gm4.out ==="
$v = 'F:\OpenASH2605\verdict_gm4.out'
if (Test-Path $v) { Get-Content $v -Encoding UTF8 }
