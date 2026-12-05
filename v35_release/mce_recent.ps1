# mce_recent.ps1 - read-only: key lines of the newest WSL kernel-panic reports (signature check)
$d = "$env:LOCALAPPDATA\Temp\wsl-crashes"
"=== now $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') ==="
Get-ChildItem $d -File -Force | Sort-Object LastWriteTime | Select-Object -Last 3 | ForEach-Object {
    $lines = Get-Content $_.FullName -Encoding UTF8 -ErrorAction SilentlyContinue
    "--- $($_.LastWriteTime.ToString('MM-dd HH:mm:ss'))  $($_.Name.Substring(0, 34))  ($($lines.Count) lines) ---"
    $lines | Where-Object { $_ -match 'Machine Check Exception|Machine check:|Kernel panic|PROCESSOR 0:|Comm: |WARNING: ' } | Select-Object -First 6 | ForEach-Object { $l = ($_ -replace '[^\x20-\x7E]', '?'); "  " + $l.Substring(0, [Math]::Min(150, $l.Length)) }
}
"=== all panic reports by time (count per day) ==="
Get-ChildItem $d -File -Force | Group-Object { $_.LastWriteTime.ToString('MM-dd') } | ForEach-Object { "{0}: {1}" -f $_.Name, $_.Count }
