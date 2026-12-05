# proc_360_check.ps1 - read-only: are 360Tray / other 360 processes alive now, when did they start, what is vmmem doing
"=== now $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') ==="
"=== all processes with 360 / Qihoo / ZhuDong / SoftMgr / vmmem in the name ==="
Get-Process | Where-Object { $_.Name -match '360|Qihoo|ZhuDong|SoftMgr|vmmem|wsl' } | Sort-Object Name | ForEach-Object {
    $st = ''; try { $st = $_.StartTime.ToString('MM-dd HH:mm:ss') } catch { $st = '(no access)' }
    $cpu = ''; try { $cpu = [math]::Round($_.CPU, 0) } catch { $cpu = 'n/a' }
    "{0,-18} pid {1,6} started {2,-15} cpu(s) {3,8}  ws {4,7:N0} MB" -f $_.Name, $_.Id, $st, $cpu, ($_.WorkingSet64 / 1MB)
}
"=== 360Tray via WMI (includes processes this user cannot open) ==="
Get-CimInstance Win32_Process -Filter "Name LIKE '360%' OR Name LIKE '%ZhuDong%'" | ForEach-Object {
    $ct = ''; try { $ct = ([Management.ManagementDateTimeConverter]::ToDateTime($_.CreationDate)).ToString('MM-dd HH:mm:ss') } catch { $ct = $_.CreationDate }
    "{0,-18} pid {1,6} created {2}  parent {3,6}  cmd: {4}" -f $_.Name, $_.ProcessId, $ct, $_.ParentProcessId, ($_.CommandLine -replace '\s+', ' ').Substring(0, [Math]::Min(90, ($_.CommandLine -replace '\s+', ' ').Length))
}
"=== WSL VM compute processes ==="
Get-CimInstance Win32_Process -Filter "Name='vmmemWSL' OR Name='vmmem' OR Name='wslservice.exe' OR Name='wsl.exe' OR Name='wslhost.exe'" | ForEach-Object {
    $ct = ''; try { $ct = ([Management.ManagementDateTimeConverter]::ToDateTime($_.CreationDate)).ToString('MM-dd HH:mm:ss') } catch { $ct = $_.CreationDate }
    "{0,-16} pid {1,6} created {2}  parent {3}" -f $_.Name, $_.ProcessId, $ct, $_.ParentProcessId
}
