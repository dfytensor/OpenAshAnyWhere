# halt_status.ps1 - read-only: has anything changed since the halt? (new kernel panics, BIOS / microcode version, last boot, WSL state)
"=== now $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') ==="
"=== last boot / uptime ==="
$os = Get-CimInstance Win32_OperatingSystem
"last boot {0}  (up {1:N1} h)" -f $os.LastBootUpTime.ToString('yyyy-MM-dd HH:mm:ss'), ((Get-Date) - $os.LastBootUpTime).TotalHours
"=== BIOS / microcode ==="
$b = Get-CimInstance Win32_BIOS
"BIOS {0}  released {1}" -f $b.SMBIOSBIOSVersion, $b.ReleaseDate.ToString('yyyy-MM-dd')
$cp = Get-ItemProperty 'HKLM:\HARDWARE\DESCRIPTION\System\CentralProcessor\0'
"CPU {0}" -f $cp.ProcessorNameString.Trim()
"microcode: current {1}  previous {0}" -f $cp.'Previous Update Revision', $cp.'Update Revision'   # REG_BINARY printed as bytes
"=== kernel panic reports (all) ==="
$d = "$env:LOCALAPPDATA\Temp\wsl-crashes"
if (Test-Path $d) { Get-ChildItem $d -File | Sort-Object LastWriteTime | ForEach-Object { "{0}  {1}" -f $_.LastWriteTime.ToString('MM-dd HH:mm:ss'), $_.Name.Substring(0, 24) } } else { "(no wsl-crashes dir)" }
"=== WSL state ==="
wsl -l -v 2>&1 | ForEach-Object { $_ -replace "`0", "" }
"=== our background jobs (wsl / python launched by the harness) ==="
Get-Process -Name wsl, wslhost, vmmemWSL, vmmem -ErrorAction SilentlyContinue | ForEach-Object { "{0,-12} pid {1,6}" -f $_.Name, $_.Id }
"(end)"
