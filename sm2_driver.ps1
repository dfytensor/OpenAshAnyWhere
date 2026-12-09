# sm2_driver.ps1 - Windows-side driver for the SM-2 chain (dw = dy with a smaller side-memory upgrade, 4 heads x 256, funded from the FFN, at 80k steps
#   vs the existing dy@80k, with a shrink-FFN-only control arm that runs only if dw does not beat dy by 2%;
#   then the official bench, an L=2048 per-position probe and the verdict).
#   1) It waits until the GM-3 chain has finished (its status file says DONE or FAILED).
#   2) It frees E: space by deleting RESUME ARCHIVES ONLY (never final weights or logs): GM-3's own (only if GM-3 is DONE or was
#      stopped by the 40k gate) and those of two long-completed arms (dms@160k, dms8@160k, finished on 2026-12-01).
#   3) Every 2 minutes it calls the in-WSL supervisor, which relaunches chain_sm2.sh when the chain is neither running nor finished.
#   Stops when the status file says done or failed, or after the tick limit.
#   Do not kill this process while the chain is running; let it run to its tick limit or to completion.
#   The chain needs up to about 7 hours (dw at about 150 ms per step for 80k steps, plus the control arm at about 128 ms, plus bench);
#   270 ticks x 2 min = 9 h after GM-3.
param([int]$MaxTicks = 270, [int]$SleepSec = 120, [int]$MaxWaitTicks = 240)
$gm3 = 'E:\OpenASH_loom\gm3_status.txt'
$st = 'E:\OpenASH_loom\sm2_status.txt'
function Gm3State {
    if (-not (Test-Path $gm3)) { return 'none' }
    $raw = Get-Content $gm3 -Raw -Encoding UTF8 -ErrorAction SilentlyContinue
    if ($raw -match 'gm3 chain DONE') { return 'done' }
    if ($raw -match 'gm3 chain FAILED') { return 'failed' }
    return 'running'
}
function Done { (Test-Path $st) -and ((Get-Content $st -Raw -Encoding UTF8 -ErrorAction SilentlyContinue) -match 'sm2 chain DONE|sm2 chain FAILED') }
for ($i = 1; $i -le $MaxWaitTicks; $i++) {
    $g = Gm3State
    if ($g -eq 'done' -or $g -eq 'failed') { "GM-3 is $g (wait tick $i) $(Get-Date -Format 'HH:mm:ss')"; break }
    if ($i -eq 1) { "waiting for GM-3 $(Get-Date -Format 'HH:mm:ss')" }
    Start-Sleep -Seconds $SleepSec
}
$g = Gm3State
if ($g -ne 'done' -and $g -ne 'failed') { "GM-3 still not finished after $MaxWaitTicks wait ticks - NOT starting SM-2"; exit 2 }
# ---- free E: space: resume archives only ----
$res = @('E:\OpenASH_loom\full_v53dms_160k\resume_latest.pt', 'E:\OpenASH_loom\full_v53dms8_160k\resume_latest.pt')
if ($g -eq 'done' -or (Test-Path 'E:\OpenASH_loom\full_gdnm3_160k\KILLED_40k')) { $res += 'E:\OpenASH_loom\full_gdnm3_160k\resume_latest.pt' }
foreach ($f in $res) { if (Test-Path $f) { Remove-Item $f -Force; "deleted resume archive: $f" } }
"E: free after cleanup: {0:N2} GiB" -f ((Get-PSDrive E).Free/1GB)
for ($i = 1; $i -le $MaxTicks; $i++) {
    if (Done) { "chain finished before tick $i"; break }
    "tick $i  $(Get-Date -Format 'HH:mm:ss')"
    wsl -e bash -lc 'cd /mnt/f/OpenASH2605 && bash sm2_supervise.sh' 2>&1 | ForEach-Object { $_ -replace '[^\x20-\x7E]', '?' } | Select-Object -Last 2
    if (Done) { "chain finished at tick $i"; break }
    Start-Sleep -Seconds $SleepSec
}
"=== sm2 status (tail) ==="
if (Test-Path $st) { Get-Content $st -Encoding UTF8 | Select-Object -Last 40 }
"=== verdict ==="
$v = 'F:\OpenASH2605\verdict_sm2.out'
if (Test-Path $v) { Get-Content $v -Encoding UTF8 }
