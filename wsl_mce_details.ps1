# wsl_mce_details.ps1 - read-only: the full machine-check section of every WSL kernel-panic report
$d = "$env:LOCALAPPDATA\Temp\wsl-crashes"
"=== now $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') ==="
Get-ChildItem $d -File -Force | Sort-Object LastWriteTime | ForEach-Object {
    $lines = Get-Content $_.FullName -Encoding UTF8 -ErrorAction SilentlyContinue
    ""
    "--- $($_.Name)  ($($_.LastWriteTime.ToString('MM-dd HH:mm:ss')), $($lines.Count) lines) ---"
    $i = 0; for ($k = 0; $k -lt $lines.Count; $k++) { if ($lines[$k] -match 'mce:|Hardware Error|Machine check|Machine Check|TSC|mce: \[|MCi_STATUS|Bank|PROCESSOR CONTEXT|Microcode|mce: Use') { $i = $k; break } }
    if ($i -gt 0) { $lines[[Math]::Max(0, $i - 3)..($lines.Count - 1)] | ForEach-Object { $l = ($_ -replace '[^\x20-\x7E]', '?'); "  " + $l.Substring(0, [Math]::Min(175, $l.Length)) } }
    else { "  (no mce lines matched; last 6 lines follow)"; $lines | Select-Object -Last 6 | ForEach-Object { $l = ($_ -replace '[^\x20-\x7E]', '?'); "  " + $l.Substring(0, [Math]::Min(175, $l.Length)) } }
}
""
"=== host-side hardware error records (WHEA-Logger, Kernel-Power 41 bugchecks, MemoryDiagnostics; last 60 days) ==="
Get-WinEvent -FilterHashtable @{LogName='System'; ProviderName='Microsoft-Windows-WHEA-Logger'; StartTime=(Get-Date).AddDays(-60)} -ErrorAction SilentlyContinue | Sort-Object TimeCreated | Select-Object -Last 12 | ForEach-Object { "{0}  id {1}  {2}" -f $_.TimeCreated.ToString('MM-dd HH:mm:ss'), $_.Id, (($_.Message -replace "`r`n", ' ') -replace '[^\x20-\x7E]', '?').Substring(0, 120) }
Get-WinEvent -FilterHashtable @{LogName='System'; Id=41, 1001, 6008; StartTime=(Get-Date).AddDays(-60)} -ErrorAction SilentlyContinue | Sort-Object TimeCreated | Select-Object -Last 8 | ForEach-Object { "{0}  {1} id {2}  {3}" -f $_.TimeCreated.ToString('MM-dd HH:mm:ss'), $_.ProviderName, $_.Id, (($_.Message -replace "`r`n", ' ') -replace '[^\x20-\x7E]', '?').Substring(0, 100) }
"(end)"
