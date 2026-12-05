# teardown2_forensics.ps1 - read-only: everything Windows logged around the second WSL teardown (08:36-08:43), all Hyper-V / WSL sources
# NOTE: ASCII-only file (Windows PowerShell 5.1 mis-decodes BOM-less UTF-8)
$from = [datetime]'2026-12-05 08:36:00'; $to = [datetime]'2026-12-05 08:43:00'
function Line($e) { $msg = ($e.Message -replace "`r`n", ' '); if ($null -eq $msg) { $msg = '' }; $a = ($msg -replace '[^\x20-\x7E]', '?'); "{0}  {1,-44} {2,6}  {3}" -f $e.TimeCreated.ToString('HH:mm:ss'), $e.ProviderName, $e.Id, $a.Substring(0, [Math]::Min(110, $a.Length)) }
"=== now $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') ==="
"=== System: Hyper-V-VmSwitch NIC create/delete + pause events (first 40) ==="
Get-WinEvent -FilterHashtable @{LogName='System'; ProviderName='Microsoft-Windows-Hyper-V-VmSwitch'; StartTime=$from; EndTime=$to} -ErrorAction SilentlyContinue | Where-Object { $_.Id -in 233, 234, 69, 71, 0, 292, 285 } | Sort-Object TimeCreated | Select-Object -First 40 | ForEach-Object { Line $_ }
"=== System: everything that is NOT VmSwitch in the window ==="
Get-WinEvent -FilterHashtable @{LogName='System'; StartTime=$from; EndTime=$to} -ErrorAction SilentlyContinue | Where-Object { $_.ProviderName -ne 'Microsoft-Windows-Hyper-V-VmSwitch' } | Sort-Object TimeCreated | ForEach-Object { Line $_ }
"=== Application log in the window ==="
Get-WinEvent -FilterHashtable @{LogName='Application'; StartTime=$from; EndTime=$to} -ErrorAction SilentlyContinue | Sort-Object TimeCreated | ForEach-Object { Line $_ }
"=== Hyper-V Compute / Worker / WSL-specific operational logs in the window ==="
foreach ($log in 'Microsoft-Windows-Hyper-V-Compute-Operational', 'Microsoft-Windows-Hyper-V-Compute-Admin', 'Microsoft-Windows-Hyper-V-Worker-Admin', 'Microsoft-Windows-Hyper-V-Worker-Operational', 'Microsoft-Windows-Subsystem-Linux/Operational', 'Microsoft-Windows-Subsystem-Linux') {
    $evs = Get-WinEvent -FilterHashtable @{LogName=$log; StartTime=$from; EndTime=$to} -ErrorAction SilentlyContinue
    if ($evs) { "--- $log ($($evs.Count) events; first 12) ---"; $evs | Sort-Object TimeCreated | Select-Object -First 12 | ForEach-Object { Line $_ } }
    else { "--- $log : no events (or log not enabled)" }
}
"=== scheduled tasks that ran in the window ==="
Get-ScheduledTask -ErrorAction SilentlyContinue | ForEach-Object { $i = $_ | Get-ScheduledTaskInfo -ErrorAction SilentlyContinue; if ($i -and $i.LastRunTime -ge $from -and $i.LastRunTime -le $to) { "{0}  {1,-40} result={2}" -f $i.LastRunTime.ToString('HH:mm:ss'), $_.TaskName, $i.LastTaskResult } }
"=== WSL diagnostic logs written recently ==="
Get-ChildItem "$env:LOCALAPPDATA\Temp", "$env:TEMP" -Filter '*.log' -ErrorAction SilentlyContinue | Where-Object { $_.Name -match 'wsl|diag' -and $_.LastWriteTime -ge $from } | Sort-Object LastWriteTime | ForEach-Object { "{0}  {1,8:N0} B  {2}" -f $_.LastWriteTime.ToString('HH:mm:ss'), $_.Length, $_.FullName }
Get-ChildItem "$env:LOCALAPPDATA\Temp" -Directory -ErrorAction SilentlyContinue | Where-Object { $_.Name -match 'wsl' -and $_.LastWriteTime -ge $from.AddHours(-1) } | ForEach-Object { "dir {0}  {1}" -f $_.LastWriteTime.ToString('HH:mm:ss'), $_.FullName }
"=== memory now ==="
$os = Get-CimInstance Win32_OperatingSystem; "free {0:N1} GB of {1:N1} GB" -f ($os.FreePhysicalMemory / 1MB), ($os.TotalVisibleMemorySize / 1MB)
