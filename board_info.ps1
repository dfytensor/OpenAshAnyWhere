# board_info.ps1 - read-only: motherboard / BIOS identification and available removable drives (for BIOS update preparation)
"=== now $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') ==="
"=== Base board ==="
Get-CimInstance Win32_BaseBoard | ForEach-Object { "Manufacturer : {0}`nProduct      : {1}`nVersion      : {2}`nSerial       : {3}" -f $_.Manufacturer, $_.Product, $_.Version, $_.SerialNumber }
"=== BIOS ==="
Get-CimInstance Win32_BIOS | ForEach-Object { "SMBIOS version : {0}`nManufacturer   : {1}`nRelease date   : {2}`nSMBIOS present : {3}  UEFI : {4}" -f $_.SMBIOSBIOSVersion, $_.Manufacturer, $_.ReleaseDate.ToString('yyyy-MM-dd'), $_.SMBIOSPresent, $_.PrimaryBIOS }
"=== Computer system ==="
Get-CimInstance Win32_ComputerSystem | ForEach-Object { "Vendor : {0}  Model : {1}  System family: {2}" -f $_.Manufacturer, $_.Model, $_.SystemFamily }
"=== Secure Boot / device guard ==="
try { "SecureBoot enabled: {0}" -f (Confirm-SecureBootUEFI) } catch { "SecureBoot: (query failed: {0})" -f $_.Exception.Message }
"=== Removable / USB drives ==="
Get-CimInstance Win32_LogicalDisk | ForEach-Object { "{0}:  type {1}  fs {2}  size {3,8:N1} GB  free {4,8:N1} GB  volume {5}" -f $_.DeviceID, $_.DriveType, $_.FileSystem, ($_.Size / 1GB), ($_.FreeSpace / 1GB), $_.VolumeName }
Get-Disk | Sort-Object Number | ForEach-Object { "disk {0}: {1}  bus {2}  {3:N1} GB  boot {4}  style {5}" -f $_.Number, $_.FriendlyName, $_.BusType, ($_.Size / 1GB), $_.IsBoot, $_.PartitionStyle }
"=== Memory (speed as configured) ==="
Get-CimInstance Win32_PhysicalMemory | Select-Object -First 4 | ForEach-Object { "{0}  {1} GB  configured {2} MHz  speed {3} MHz  {4}" -f $_.DeviceLocator, [math]::Round($_.Capacity / 1GB), $_.ConfiguredClockSpeed, $_.Speed, $_.PartNumber.Trim() }
