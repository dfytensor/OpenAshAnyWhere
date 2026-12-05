# bios_fetch.ps1 - download the official BIOS package for PRIME Z790-V WIFI (1846) from ASUS, verify SHA-256 against the value
#   published on the support page, extract, list contents. Read-only with respect to the system; writes only to F:\BIOS_PRIME-Z790-V-WIFI_1846.
$ErrorActionPreference = 'Stop'
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
$dir = 'F:\BIOS_PRIME-Z790-V-WIFI_1846'
New-Item -ItemType Directory -Force -Path $dir | Out-Null
$name = 'PRIME-Z790-V-WIFI-ASUS-1846.zip'
$url = "https://dlcdnets.asus.com/pub/ASUS/mb/BIOS/$name"
$zip = Join-Path $dir $name
$expect = 'C07327D5EC25C5F58CE1660F4F9959340378D24260888C707590181E7CFAD5A9'   # SHA-256 shown on the ASUS support page for version 1846
"=== now $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') ==="
"=== download ==="
"url: $url"
try {
    $sw = [Diagnostics.Stopwatch]::StartNew()
    Invoke-WebRequest -Uri $url -OutFile $zip -UseBasicParsing -UserAgent 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)' -TimeoutSec 300
    "downloaded {0:N1} MB in {1:N0} s" -f ((Get-Item $zip).Length / 1MB), $sw.Elapsed.TotalSeconds
} catch {
    "DOWNLOAD FAILED: $($_.Exception.Message)"
    exit 1
}
"=== verify ==="
$h = (Get-FileHash $zip -Algorithm SHA256).Hash
"sha256 actual   : $h"
"sha256 expected : $expect"
if ($h -ne $expect) { "!! HASH MISMATCH - do not use this file"; exit 2 }
"SHA-256 MATCH"
"=== extract ==="
$ext = Join-Path $dir 'extracted'
if (Test-Path $ext) { Remove-Item $ext -Recurse -Force }
Expand-Archive -Path $zip -DestinationPath $ext -Force
Get-ChildItem $ext -Recurse -File | ForEach-Object { "{0,12:N0} B  {1}" -f $_.Length, $_.FullName.Substring($dir.Length + 1) }
"=== sign / version of extracted executables (if any) ==="
Get-ChildItem $ext -Recurse -Include *.exe, *.cap, *.rom | ForEach-Object {
    $sig = if ($_.Extension -eq '.exe') { (Get-AuthenticodeSignature $_.FullName) } else { $null }
    "{0}  sha256 {1}  sig: {2}" -f $_.Name, (Get-FileHash $_.FullName -Algorithm SHA256).Hash.Substring(0, 16), $(if ($sig) { "$($sig.Status) / $($sig.SignerCertificate.Subject)" } else { '(not an exe)' })
}
