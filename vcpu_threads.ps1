# vcpu_threads.ps1 — WSL 虚拟机的 vCPU 线程在宿主上的落核（P 核 = 逻辑 0–15，E 核 = 16–27）、优先级、每线程 CPU 时间增量
$procs = Get-Process -Name vmmemWSL, vmmem, vmwp -ErrorAction SilentlyContinue
foreach ($p in $procs) {
    "=== $($p.Name) pid=$($p.Id) priority=$($p.PriorityClass) base=$([int]$p.BasePriority) affinity=$($p.ProcessorAffinity) ==="
    $t0 = @{}
    foreach ($t in $p.Threads) { $t0[$t.Id] = $t.TotalProcessorTime.TotalMilliseconds }
    Start-Sleep -Seconds 3
    $rows = foreach ($t in $p.Threads) {
        $d = ($t.TotalProcessorTime.TotalMilliseconds - $t0[$t.Id]) / 3000 * 100
        if ($d -gt 5) {
            $cpu = $t.CurrentProcessorNumber
            [pscustomobject]@{ tid = $t.Id; cpuPct = [math]::Round($d, 0); logical = $cpu; kind = if ($cpu -lt 16) { 'P-core (phys ' + [math]::Floor($cpu / 2) + ')' } else { 'E-core' }; prio = [int]$t.PriorityLevel; base = [int]$t.BasePriority; state = "$($t.ThreadState)"; ideal = $t.IdealProcessor }
        }
    }
    if ($rows) { $rows | Sort-Object cpuPct -Descending | Format-Table -AutoSize | Out-String -Width 160 } else { "(no thread above 5% CPU)" }
}
"=== logical processor map ==="
Get-CimInstance Win32_Processor | Select-Object -First 1 | ForEach-Object { "cores=$($_.NumberOfCores) logical=$($_.NumberOfLogicalProcessors) $($_.Name.Trim())" }
