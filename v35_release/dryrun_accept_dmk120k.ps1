# dryrun_accept_dmk120k.ps1 — 用 dmk@160k 链的归档结果空跑 verdict_accept_dmk120k.py（临时文件跑完即删）
Set-Location 'F:\OpenASH2605'
$pairs = @(@('ceval_sft_dmk160k.json', 'ceval_sft_dmk120k.json'), @('ceval_grpo_dmk160k.json', 'ceval_grpo_dmk120k.json'), @('ceval_grpo_dmk160k_c.json', 'ceval_grpo_dmk120k_c.json'))
foreach ($p in $pairs) { Copy-Item $p[0] $p[1] -Force }
New-Item -ItemType Directory -Force -Path 'E:\OpenASH_loom\accept\sft_dmk120k_dryrun' | Out-Null
if (-not (Test-Path 'E:\OpenASH_loom\accept\sft_dmk120k')) {
    New-Item -ItemType Directory -Force -Path 'E:\OpenASH_loom\accept\sft_dmk120k' | Out-Null
    Copy-Item 'E:\OpenASH_loom\accept\sft_dmk160k\sft_log.json' 'E:\OpenASH_loom\accept\sft_dmk120k\sft_log.json' -Force
    $created = $true
} else { $created = $false }
$env:PYTHONIOENCODING = 'utf-8'
$p = Start-Process -FilePath '.venv\Scripts\python.exe' -ArgumentList @('-u', 'verdict_accept_dmk120k.py') -NoNewWindow -Wait -PassThru -RedirectStandardOutput 'verdict_accept_dmk120k_dryrun.out' -RedirectStandardError 'verdict_accept_dmk120k_dryrun.err'
"dry-run exit=$($p.ExitCode)"
if ($created) { Remove-Item 'E:\OpenASH_loom\accept\sft_dmk120k' -Recurse -Force }
Remove-Item 'E:\OpenASH_loom\accept\sft_dmk120k_dryrun' -Recurse -Force -ErrorAction SilentlyContinue
foreach ($p in $pairs) { Remove-Item $p[1] -Force }
"temp json left: $(@(Get-ChildItem ceval_*dmk120k*.json -ErrorAction SilentlyContinue | Where-Object { $_.Name -notmatch 'full_v53dmk_120k' }).Count) | sft_dmk120k dir exists: $(Test-Path 'E:\OpenASH_loom\accept\sft_dmk120k')"
Get-Content verdict_accept_dmk120k_dryrun.out -Encoding UTF8 | Select-Object -Skip 5 -First 12
"..."
Get-Content verdict_accept_dmk120k_dryrun.out -Encoding UTF8 | Select-Object -Last 2
Get-Content verdict_accept_dmk120k_dryrun.err -Encoding UTF8 | Select-Object -Last 3
