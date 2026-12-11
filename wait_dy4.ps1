# wait_dy4.ps1 - waits for the dy4 chain to finish (status file says DONE or FAILED), then prints the status tail and the verdict.
#   Used only to get a completion notification; it does not touch the chain.
$st = 'E:\OpenASH_loom\dy4_status.txt'
$deadline = (Get-Date).AddHours(6.5)
while ((Get-Date) -lt $deadline) {
    if ((Test-Path $st) -and ((Get-Content $st -Raw -Encoding UTF8 -ErrorAction SilentlyContinue) -match 'dy4 chain DONE|dy4 chain FAILED')) { break }
    Start-Sleep -Seconds 300
}
"=== dy4 status (tail) ==="
if (Test-Path $st) { Get-Content $st -Encoding UTF8 | Select-Object -Last 30 }
"=== verdict_dy4.out ==="
$v = 'F:\OpenASH2605\verdict_dy4.out'
if (Test-Path $v) { Get-Content $v -Encoding UTF8 }
