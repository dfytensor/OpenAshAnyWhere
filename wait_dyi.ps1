# wait_dyi.ps1 - waits for the dyi chain to finish (status file says DONE or FAILED), then prints the status tail and the verdict.
#   Used only to get a completion notification; it does not touch the chain.
$st = 'E:\OpenASH_loom\dyi_status.txt'
$deadline = (Get-Date).AddHours(8.5)
while ((Get-Date) -lt $deadline) {
    if ((Test-Path $st) -and ((Get-Content $st -Raw -Encoding UTF8 -ErrorAction SilentlyContinue) -match 'dyi chain DONE|dyi chain FAILED')) { break }
    Start-Sleep -Seconds 300
}
"=== dyi status (tail) ==="
if (Test-Path $st) { Get-Content $st -Encoding UTF8 | Select-Object -Last 45 }
"=== verdict_dyi.out ==="
$v = 'F:\OpenASH2605\verdict_dyi.out'
if (Test-Path $v) { Get-Content $v -Encoding UTF8 }
