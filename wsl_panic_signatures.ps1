# wsl_panic_signatures.ps1 - read-only: first and last lines of every WSL kernel-panic report (signature comparison), WSL package version
$d = "$env:LOCALAPPDATA\Temp\wsl-crashes"
"=== now $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') ==="
Get-ChildItem $d -File -Force | Sort-Object LastWriteTime | ForEach-Object {
    $lines = Get-Content $_.FullName -Encoding UTF8 -ErrorAction SilentlyContinue
    "--- $($_.Name)  ($($_.LastWriteTime.ToString('MM-dd HH:mm:ss')), $($lines.Count) lines) ---"
    $lines | Select-Object -First 3 | ForEach-Object { $l = ($_ -replace '[^\x20-\x7E]', '?'); "  head: " + $l.Substring(0, [Math]::Min(150, $l.Length)) }
    $lines | Where-Object { $_ -match 'Comm: |Kernel panic|panic|BUG:|RIP: |Not tainted' } | Select-Object -First 5 | ForEach-Object { $l = ($_ -replace '[^\x20-\x7E]', '?'); "  key : " + $l.Substring(0, [Math]::Min(150, $l.Length)) }
    $lines | Select-Object -Last 3 | ForEach-Object { $l = ($_ -replace '[^\x20-\x7E]', '?'); "  tail: " + $l.Substring(0, [Math]::Min(150, $l.Length)) }
}
"=== WSL package ==="
Get-AppxPackage -Name '*WindowsSubsystemForLinux*' -ErrorAction SilentlyContinue | ForEach-Object { "{0}  version {1}  installed {2}" -f $_.Name, $_.Version, $_.InstallLocation }
Get-ChildItem 'C:\Program Files\WSL' -Filter '*.exe' -ErrorAction SilentlyContinue | Where-Object { $_.Name -in 'wsl.exe', 'wslservice.exe', 'wslhost.exe' } | ForEach-Object { "{0,-16} {1}  {2}" -f $_.Name, $_.VersionInfo.ProductVersion, $_.LastWriteTime.ToString('yyyy-MM-dd HH:mm') }
if (Test-Path "$env:LOCALAPPDATA\Microsoft\WindowsApps\wsl.exe") { "Store alias: $((Get-Item "$env:LOCALAPPDATA\Microsoft\WindowsApps\wsl.exe").VersionInfo.ProductVersion)" }
"=== GPU driver ==="
nvidia-smi --query-gpu=driver_version --format=csv,noheader
