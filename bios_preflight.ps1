# bios_preflight.ps1 - read-only pre-flight for a BIOS update: BitLocker, VMD/RST storage mode, EFI system partition (FAT32 staging option),
#   elevation, removable media, secure boot (via registry), fast startup / hibernation (affects whether "shutdown" really reboots)
"=== now $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') ==="
"=== elevation ==="
$isAdmin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
"running as administrator: $isAdmin"
"=== BitLocker ==="
try { Get-BitLockerVolume -ErrorAction Stop | ForEach-Object { "{0}  status {1}  protection {2}  encrypted {3}%" -f $_.MountPoint, $_.VolumeStatus, $_.ProtectionStatus, $_.EncryptionPercentage } } catch { "(Get-BitLockerVolume failed: $($_.Exception.Message))"; cmd /c "manage-bde -status C: 2>&1" | Select-Object -First 12 }
"=== disk encryption by other means (device encryption / status) ==="
try { (Get-CimInstance -Namespace root\cimv2\security\microsoftvolumeencryption -ClassName Win32_EncryptableVolume -ErrorAction Stop | ForEach-Object { "{0}  protection status {1}  conversion status {2}" -f $_.DriveLetter, $_.ProtectionStatus, $_.ConversionStatus }) } catch { "(not queryable)" }
"=== storage mode: Intel VMD / RST controllers present? (BIOS default after update must match) ==="
Get-PnpDevice -PresentOnly -ErrorAction SilentlyContinue | Where-Object { $_.FriendlyName -match 'VMD|RST|RAID|Optane|NVMe|Standard NVM' -and $_.Class -match 'SCSIAdapter|System|Storage|hdc' } | ForEach-Object { "{0,-10} {1,-40} {2}" -f $_.Class, $_.FriendlyName, $_.Status }
Get-CimInstance Win32_SCSIController | ForEach-Object { "SCSI controller: {0}  driver {1}" -f $_.Name, $_.DriverName }
"=== EFI system partition (FAT32; always readable by the UEFI, usable to stage the BIOS file if no USB stick) ==="
Get-Partition -ErrorAction SilentlyContinue | Where-Object { $_.GptType -eq '{c12a7328-f81f-11d2-ba4b-00a0c93ec93b}' -or $_.Type -eq 'System' } | ForEach-Object { "ESP: disk {0} partition {1}  size {2:N0} MB  drive letter '{3}'" -f $_.DiskNumber, $_.PartitionNumber, ($_.Size / 1MB), $_.DriveLetter }
"=== removable media ==="
$r = Get-CimInstance Win32_LogicalDisk -Filter "DriveType=2"; if ($r) { $r | ForEach-Object { "{0}:  fs {1}  size {2:N1} GB  free {3:N1} GB" -f $_.DeviceID, $_.FileSystem, ($_.Size / 1GB), ($_.FreeSpace / 1GB) } } else { "(no removable drive connected)" }
"=== fast startup / hibernation ==="
$pf = (Get-ItemProperty 'HKLM:\SYSTEM\CurrentControlSet\Control\Session Manager\Power' -ErrorAction SilentlyContinue); "HiberbootEnabled (fast startup): $($pf.HiberbootEnabled)  HibernateEnabled: $($pf.HibernateEnabled)"
"=== secure boot (registry view) ==="
$sb = Get-ItemProperty 'HKLM:\SYSTEM\CurrentControlSet\Control\SecureBoot\State' -ErrorAction SilentlyContinue; "UEFISecureBootEnabled: $($sb.UEFISecureBootEnabled)"
"=== firmware type / boot mode ==="
"firmware_type (cmd env): $(cmd /c 'echo %firmware_type%')"
"=== pending Windows updates / pending reboot flags ==="
"CBS pending reboot: $(Test-Path 'HKLM:\SOFTWARE\Microsoft\Windows\CurrentVersion\Component Based Servicing\RebootPending')  WU reboot required: $(Test-Path 'HKLM:\SOFTWARE\Microsoft\Windows\CurrentVersion\WindowsUpdate\Auto Update\RebootRequired')"
