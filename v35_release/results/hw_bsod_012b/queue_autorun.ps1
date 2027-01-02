# queue_autorun.ps1 (temp) - at logon after a fresh boot: relaunch the UFW queue (DS40 -> DA40) when armed and not already running.
#   Armed by the marker file E:\OpenASH_loom\QUEUE_AUTORESUME_ON (delete it to disarm). Runs only within 30 minutes of a boot.
$ErrorActionPreference = 'Stop'
$marker = 'E:\OpenASH_loom\QUEUE_AUTORESUME_ON'
$pidf   = 'E:\OpenASH_loom\QUEUE_DRIVER_PID'
$log    = 'C:\Users\Administrator\AppData\Local\Temp\opencode\queue_autorun.log'
$qs     = 'C:\Users\Administrator\AppData\Local\Temp\opencode\queue_ds40_da40.ps1'
function Say($m) { ("{0:yyyy-MM-dd HH:mm:ss} {1}" -f (Get-Date), $m) | Out-File -FilePath $log -Encoding UTF8 -Append }
Say 'invoked'
if (-not (Test-Path $marker)) { Say 'not armed -> exit'; exit 0 }
$up = (Get-Date) - (Get-CimInstance Win32_OperatingSystem).LastBootUpTime
if ($up.TotalMinutes -gt 30) { Say ('boot was {0:N0} min ago -> not a fresh boot -> exit' -f $up.TotalMinutes); exit 0 }
if (Test-Path $pidf) {
    $p = 0
    [void][int]::TryParse((Get-Content $pidf -Raw).Trim(), [ref]$p)
    if ($p -gt 0) {
        $q = Get-CimInstance Win32_Process -Filter "ProcessId=$p" -ErrorAction SilentlyContinue
        if ($q -and ($q.CommandLine -match 'queue_ds40_da40')) { Say "queue driver pid $p already running -> exit"; exit 0 }
    }
}
$r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{ CommandLine = ('powershell.exe -NoProfile -ExecutionPolicy Bypass -File "' + $qs + '"') }
if ($r.ReturnValue -eq 0) { Set-Content -Path $pidf -Value $r.ProcessId -Encoding ASCII }
Say ('relaunched queue: ReturnValue={0} pid={1}' -f $r.ReturnValue, $r.ProcessId)
exit 0
