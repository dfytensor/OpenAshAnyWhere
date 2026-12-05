# bios_stage_elevated.ps1 - runs ELEVATED (UAC). Prepares the BIOS update for PRIME Z790-V WIFI. It only:
#   1. logs BitLocker / device-encryption and Secure Boot state (read-only),
#   2. copies the SHA-256-verified BIOS file to a USB drive (if one with a usable file system is plugged in) or, failing that,
#      to a new folder \BIOS_1846\ on the EFI System Partition (FAT32, readable by the UEFI), re-verifying the hash of the copy,
#   3. touches no boot files. Every step is appended to stage_log.txt.
# NOTE: keep this file ASCII-only (Windows PowerShell 5.1 mis-decodes BOM-less UTF-8).
$ErrorActionPreference = 'Continue'
$dir = 'F:\BIOS_PRIME-Z790-V-WIFI_1846'
$log = Join-Path $dir 'stage_log.txt'
$cap = Join-Path $dir 'extracted\PRIME-Z790-V-WIFI-ASUS-1846.CAP'
$capHash = '367E3C2690AD6C9D'   # first 16 hex chars of the extracted CAP's SHA-256 (recorded by bios_fetch.ps1)
function Log($s) { ("{0} {1}" -f (Get-Date -Format 'HH:mm:ss'), $s) | Out-File -FilePath $log -Append -Encoding utf8 }
"=== elevated staging start $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') ===" | Out-File -FilePath $log -Encoding utf8
$isAdmin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
Log "elevated: $isAdmin"

Log "--- BitLocker / device encryption ---"
try {
    $vols = Get-BitLockerVolume -ErrorAction Stop
    if ($vols) { $vols | ForEach-Object { Log ("{0}  volume status {1}  protection {2}  encrypted {3}%  protectors: {4}" -f $_.MountPoint, $_.VolumeStatus, $_.ProtectionStatus, $_.EncryptionPercentage, (($_.KeyProtector | ForEach-Object { $_.KeyProtectorType }) -join ',')) } }
    else { Log "Get-BitLockerVolume returned no volumes" }
} catch { Log "Get-BitLockerVolume failed: $($_.Exception.Message)" }
$enc = 'off'
try { $enc = (@(Get-BitLockerVolume -ErrorAction Stop | Where-Object { $_.VolumeStatus -eq 'FullyEncrypted' -or $_.EncryptionPercentage -gt 0 }).Count -gt 0) } catch {}
Log "ANY VOLUME ENCRYPTED: $enc"

Log "--- Secure Boot ---"
try { Log "SecureBoot enabled: $(Confirm-SecureBootUEFI)" } catch { Log "Confirm-SecureBootUEFI failed: $($_.Exception.Message)" }

Log "--- staging target ---"
$target = $null
$usb = Get-CimInstance Win32_LogicalDisk -Filter "DriveType=2" | Where-Object { $_.Size -gt 0 -and $_.FileSystem }
if ($usb) {
    $u = $usb | Select-Object -First 1
    $target = Join-Path ($u.DeviceID + '\') 'BIOS_1846'
    Log "USB drive found: $($u.DeviceID) fs $($u.FileSystem) size $([math]::Round($u.Size / 1GB, 1)) GB free $([math]::Round($u.FreeSpace / 1MB)) MB"
} else {
    Log "no USB drive with a file system; using the EFI System Partition"
    $taken = @(Get-CimInstance Win32_LogicalDisk | ForEach-Object { $_.DeviceID.Substring(0, 1) }) + @((Get-PSDrive -PSProvider FileSystem | ForEach-Object { $_.Name }))
    $letter = ('S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z', 'R', 'Q', 'P' | Where-Object { $taken -notcontains $_ } | Select-Object -First 1)
    if (-not $letter) { Log "no free drive letter for the ESP - staging aborted"; "STAGING FAILED" | Out-File -FilePath $log -Append -Encoding utf8; exit 1 }
    mountvol "$($letter):" /S 2>&1 | Out-Null
    if (-not (Test-Path "$($letter):\")) { Log "could not mount the ESP at $($letter): - staging aborted"; "STAGING FAILED" | Out-File -FilePath $log -Append -Encoding utf8; exit 1 }
    $esp = Get-CimInstance Win32_LogicalDisk -Filter "DeviceID='$($letter):'"
    Log ("ESP mounted at {0}  size {1} MB  free {2} MB" -f ($letter + ':'), [math]::Round($esp.Size / 1MB), [math]::Round($esp.FreeSpace / 1MB))
    $target = "$($letter):\BIOS_1846"
}
try {
    New-Item -ItemType Directory -Force -Path $target | Out-Null
    $dst = Join-Path $target 'PRIME-Z790-V-WIFI-ASUS-1846.CAP'
    Copy-Item $cap $dst -Force
    $h = (Get-FileHash $dst -Algorithm SHA256).Hash
    Log "copied to $dst  size $([math]::Round((Get-Item $dst).Length / 1MB, 1)) MB  sha256 $($h.Substring(0, 16))"
    if ($h.Substring(0, 16) -eq $capHash) { Log "copy verified: SHA-256 matches the source" } else { Log "!! COPY HASH MISMATCH" }
} catch { Log "copy failed: $($_.Exception.Message)" }
if ($letter) { mountvol "$($letter):" /D 2>&1 | Out-Null; Log "ESP drive letter released" }
Log "staging finished"
"STAGING DONE" | Out-File -FilePath $log -Append -Encoding utf8
