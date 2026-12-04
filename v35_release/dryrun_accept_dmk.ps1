# dryrun_accept_dmk.ps1 — 用 dms 链的归档结果空跑 verdict_accept_dmk.py（临时文件跑完即删，不留痕）
Set-Location 'F:\OpenASH2605'
$tmp = @('ceval_full_v53dmk_160k.json', 'ceval_sft_dmk160k.json', 'ceval_grpo_dmk160k.json', 'ceval_grpo_dmk160k_c.json')
$src = @('ceval_full_v53dms_160k.json', 'ceval_sft_dms160k.json', 'ceval_grpo_dms160k.json', 'ceval_grpo_dms160k_c.json')
for ($i = 0; $i -lt 4; $i++) { Copy-Item $src[$i] $tmp[$i] -Force }
$dry = 'E:\OpenASH_loom\accept\sft_dmk160k_dryrun'
New-Item -ItemType Directory -Force -Path 'E:\OpenASH_loom\accept\sft_dmk160k' | Out-Null
Copy-Item 'E:\OpenASH_loom\accept\sft_dms160k\sft_log.json' 'E:\OpenASH_loom\accept\sft_dmk160k\sft_log.json' -Force
$p = Start-Process -FilePath '.venv\Scripts\python.exe' -ArgumentList @('-u', 'verdict_accept_dmk.py') -NoNewWindow -Wait -PassThru -RedirectStandardOutput 'verdict_accept_dmk_dryrun.out' -RedirectStandardError 'verdict_accept_dmk_dryrun.err'
"dry-run exit=$($p.ExitCode)"
Remove-Item 'E:\OpenASH_loom\accept\sft_dmk160k' -Recurse -Force
Remove-Item $tmp -Force
Remove-Item $dry -Recurse -Force -ErrorAction SilentlyContinue
"temp json left: $(@(Get-ChildItem ceval_*dmk160k*.json -ErrorAction SilentlyContinue).Count) | sft_dmk160k dir exists: $(Test-Path 'E:\OpenASH_loom\accept\sft_dmk160k')"
Get-Content verdict_accept_dmk_dryrun.out -Encoding UTF8 | Select-Object -First 14
"..."
Get-Content verdict_accept_dmk_dryrun.out -Encoding UTF8 | Select-Object -Last 3
Get-Content verdict_accept_dmk_dryrun.err -Encoding UTF8 | Select-Object -Last 3
