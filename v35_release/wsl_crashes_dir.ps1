# wsl_crashes_dir.ps1 - read-only: list the WSL crash directory (files, times, sizes) and print the tail of the newest text logs
"=== now $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') ==="
$d = "$env:LOCALAPPDATA\Temp\wsl-crashes"
"=== $d ==="
Get-ChildItem $d -Recurse -Force -ErrorAction SilentlyContinue | Sort-Object LastWriteTime | ForEach-Object {
    $kind = if ($_.PSIsContainer) { 'dir ' } else { 'file' }
    "{0} {1}  {2,12:N0} B  {3}" -f $kind, $_.LastWriteTime.ToString('MM-dd HH:mm:ss'), $(if ($_.PSIsContainer) { 0 } else { $_.Length }), $_.FullName.Substring($d.Length + 1)
}
"=== newest text-like files: head 40 lines each (only files modified today) ==="
Get-ChildItem $d -Recurse -File -Force -ErrorAction SilentlyContinue | Where-Object { $_.LastWriteTime -ge (Get-Date).Date -and $_.Length -lt 2MB -and $_.Extension -match '\.(log|txt|json|xml|md)$|^$' } | Sort-Object LastWriteTime | Select-Object -Last 4 | ForEach-Object {
    "--- $($_.FullName.Substring($d.Length + 1))  ($($_.LastWriteTime.ToString('HH:mm:ss')), $($_.Length) B) ---"
    Get-Content $_.FullName -Encoding UTF8 -ErrorAction SilentlyContinue | Select-Object -First 40 | ForEach-Object { $l = ($_ -replace '[^\x20-\x7E]', '?'); $l.Substring(0, [Math]::Min(170, $l.Length)) }
}
