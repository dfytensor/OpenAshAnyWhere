# wsl_teardown_forensics.ps1 - read-only forensics for a WSL teardown: System / Application / Hyper-V / scheduled-task events in a time window
# NOTE: keep this file ASCII-only (Windows PowerShell 5.1 reads BOM-less files as ANSI/GBK and a mis-paired UTF-8 byte can swallow a newline)
param([string]$From = '2026-12-05 08:24:00', [string]$To = '2026-12-05 08:34:00')
$from = [datetime]::ParseExact($From, 'yyyy-MM-dd HH:mm:ss', [Globalization.CultureInfo]::InvariantCulture)
$to = [datetime]::ParseExact($To, 'yyyy-MM-dd HH:mm:ss', [Globalization.CultureInfo]::InvariantCulture)
function Line($e) { $msg = ($e.Message -replace "`r`n", ' '); if ($null -eq $msg) { $msg = '' }; "{0}  {1,-30} {2,6}  {3}" -f $e.TimeCreated.ToString('HH:mm:ss'), $e.ProviderName, $e.Id, $msg.Substring(0, [Math]::Min(140, $msg.Length)) }
"=== now $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') ==="
"=== System log $From .. $To ==="
Get-WinEvent -FilterHashtable @{LogName='System'; StartTime=$from; EndTime=$to} -ErrorAction SilentlyContinue | Sort-Object TimeCreated | ForEach-Object { Line $_ }
"=== Application log $From .. $To ==="
Get-WinEvent -FilterHashtable @{LogName='Application'; StartTime=$from; EndTime=$to} -ErrorAction SilentlyContinue | Sort-Object TimeCreated | ForEach-Object { Line $_ }
"=== Hyper-V compute / worker logs in the window ==="
foreach ($log in 'Microsoft-Windows-Hyper-V-Compute-Operational', 'Microsoft-Windows-Hyper-V-Worker-Admin', 'Microsoft-Windows-Hyper-V-VmSwitch-Operational') {
    $evs = Get-WinEvent -FilterHashtable @{LogName=$log; StartTime=$from; EndTime=$to} -ErrorAction SilentlyContinue
    if ($evs) { "--- $log ---"; $evs | Sort-Object TimeCreated | Select-Object -First 25 | ForEach-Object { Line $_ } }
}
"=== Scheduled tasks that ran in the window ==="
Get-ScheduledTask -ErrorAction SilentlyContinue | ForEach-Object { $i = $_ | Get-ScheduledTaskInfo -ErrorAction SilentlyContinue; if ($i -and $i.LastRunTime -ge $from -and $i.LastRunTime -le $to) { "{0}  {1,-46} {2}  result={3}" -f $i.LastRunTime.ToString('HH:mm:ss'), $_.TaskName, $_.State, $i.LastTaskResult } }
"=== 360-related tasks (all) ==="
Get-ScheduledTask -ErrorAction SilentlyContinue | Where-Object { $_.TaskName -match '360|ZhuDong|Qihoo' -or $_.TaskPath -match '360' } | ForEach-Object { $i = $_ | Get-ScheduledTaskInfo -ErrorAction SilentlyContinue; "{0,-30} {1,-8} last={2} next={3}" -f $_.TaskName, $_.State, $i.LastRunTime, $i.NextRunTime }
"=== security / cleanup processes and their start times ==="
Get-Process | Where-Object { $_.Name -match '360|ZhuDong|QHS|MsMpEng|NisSrv' } | ForEach-Object { $st = ''; try { $st = $_.StartTime.ToString('MM-dd HH:mm:ss') } catch { $st = '(no access)' }; "{0,-18} pid {1,6} started {2}" -f $_.Name, $_.Id, $st }
"=== WSL-related services ==="
Get-Service -Name WSLService, LxssManager, vmcompute, hns, HvHost, vmms -ErrorAction SilentlyContinue | ForEach-Object { "{0,-14} {1}" -f $_.Name, $_.Status }
"=== boot / shutdown events (last 3 days) ==="
Get-WinEvent -FilterHashtable @{LogName='System'; Id=41, 1074, 6005, 6006, 6008; StartTime=(Get-Date).AddDays(-3)} -ErrorAction SilentlyContinue | Sort-Object TimeCreated | Select-Object -Last 8 | ForEach-Object { Line $_ }
