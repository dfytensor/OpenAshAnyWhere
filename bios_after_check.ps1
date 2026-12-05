# bios_after_check.ps1 - read-only: verify the BIOS update took effect and nothing regressed (run after the machine boots again)
# NOTE: ASCII-only file (Windows PowerShell 5.1 mis-decodes BOM-less UTF-8)
"=== now $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') ==="
$os = Get-CimInstance Win32_OperatingSystem
"last boot {0}  (up {1:N1} min)" -f $os.LastBootUpTime.ToString('yyyy-MM-dd HH:mm:ss'), ((Get-Date) - $os.LastBootUpTime).TotalMinutes
"=== BIOS ==="
$b = Get-CimInstance Win32_BIOS
"BIOS version {0}  released {1}   (target: 1846; before: 1604 / 2023-12-15)" -f $b.SMBIOSBIOSVersion, $b.ReleaseDate.ToString('yyyy-MM-dd')
"=== CPU / microcode ==="
$cp = Get-ItemProperty 'HKLM:\HARDWARE\DESCRIPTION\System\CentralProcessor\0'
"CPU {0}" -f $cp.ProcessorNameString.Trim()
function Rev($bytes) { if ($bytes -and $bytes.Length -ge 4) { '0x' + ((($bytes[3], $bytes[2], $bytes[1], $bytes[0]) | ForEach-Object { '{0:X2}' -f $_ }) -join '') } else { '(none)' } }   # first DWORD, little-endian in the registry
$cur = Rev $cp.'Update Revision'; $prev = Rev $cp.'Previous Update Revision'
"microcode revision (current): 0x$cur"
"microcode revision (previous): 0x$prev"
"before the update the loaded microcode was 0x011F; the fixes for 13th/14th-gen instability are in 0x12B (and later 0x12F)"
"=== memory as configured now ==="
Get-CimInstance Win32_PhysicalMemory | Select-Object -First 4 | ForEach-Object { "{0}  {1} GB  configured {2} MHz" -f $_.DeviceLocator, [math]::Round($_.Capacity / 1GB), $_.ConfiguredClockSpeed }
"(before the update: 4200 MHz on all four sticks; JEDEC default after a BIOS reset is fine - do not enable XMP/AEMP until stable)"
"=== storage mode (must still be VMD enabled, as before) ==="
$vmd = Get-PnpDevice -PresentOnly -ErrorAction SilentlyContinue | Where-Object { $_.FriendlyName -match 'VMD' }
if ($vmd) { $vmd | ForEach-Object { "OK  {0}  {1}" -f $_.FriendlyName, $_.Status } } else { "!! no Intel VMD controller present - storage mode changed" }
Get-Disk | Sort-Object Number | ForEach-Object { "disk {0}: {1}  {2:N1} GB  boot {3}" -f $_.Number, $_.FriendlyName, ($_.Size / 1GB), $_.IsBoot }
"=== Secure Boot (registry view) / encryption ==="
$sb = Get-ItemProperty 'HKLM:\SYSTEM\CurrentControlSet\Control\SecureBoot\State' -ErrorAction SilentlyContinue
"UEFISecureBootEnabled: $($sb.UEFISecureBootEnabled)   (before the update: 0)"
$enc = Get-CimInstance -Namespace root\cimv2\security\microsoftvolumeencryption -ClassName Win32_EncryptableVolume -ErrorAction SilentlyContinue
if ($enc) { $enc | ForEach-Object { "{0} protection status {1} (0 = off, 1 = on, 2 = unknown)" -f $_.DriveLetter, $_.ProtectionStatus } } else { "encryption status: (needs admin to query; was all off before the update)" }
"=== WSL kernel-panic reports (hardware stability since the update) ==="
$d = "$env:LOCALAPPDATA\Temp\wsl-crashes"
if (Test-Path $d) { $all = Get-ChildItem $d -File | Sort-Object LastWriteTime; "total reports: $($all.Count)"; $new = $all | Where-Object { $_.LastWriteTime -gt $os.LastBootUpTime }; "reports since this boot: $(@($new).Count)"; $all | Select-Object -Last 3 | ForEach-Object { "  {0}  {1}" -f $_.LastWriteTime.ToString('MM-dd HH:mm:ss'), $_.Name.Substring(0, 24) } } else { "(no wsl-crashes dir)" }
"=== WSL state ==="
wsl -l -v 2>&1 | ForEach-Object { $_ -replace "`0", "" }
"=== bit-4 corruption watch: flagship checkpoint hashes (expected 92AA431E for dmk@160k model.pt on both disks) ==="
foreach ($p in 'E:\OpenASH_loom\full_v53dmk_160k\model.pt', 'F:\OpenASH2605\full_v53dmk_160k\model.pt', 'E:\OpenASH_loom\full_gdn_320k\model.pt', 'E:\OpenASH_loom\full_v53dmk_120k\model.pt') {
    if (Test-Path $p) { "{0}  {1}" -f (Get-FileHash $p -Algorithm SHA256).Hash.Substring(0, 16), $p } else { "(missing) $p" }
}
"BIOS AFTER CHECK DONE"
