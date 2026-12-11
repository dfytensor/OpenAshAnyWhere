# wait_dys.ps1 - waits for the dyR chain to finish (status file says DONE or FAILED), then prints the status tail and the verdict.
#   Used only to get a completion notification; it does not touch the chain.
$st = 'E:\OpenASH_loom\dys_status.txt'
$deadline = (Get-Date).AddHours(9.5)
while ((Get-Date) -lt $deadline) {
    if ((Test-Path $st) -and ((Get-Content $st -Raw -Encoding UTF8 -ErrorAction SilentlyContinue) -match 'dys chain DONE|dys chain FAILED')) { break }
    Start-Sleep -Seconds 300
}
"=== dys status (tail) ==="
if (Test-Path $st) { Get-Content $st -Encoding UTF8 | Select-Object -Last 45 }
"=== verdict_dys.out ==="
$v = 'F:\OpenASH2605\verdict_dys.out'
if (Test-Path $v) { Get-Content $v -Encoding UTF8 }
