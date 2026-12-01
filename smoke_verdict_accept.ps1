# smoke_verdict_accept.ps1 — 用现有的一份 C-Eval 结果临时复制成 8 个期望文件名，空跑 verdict_accept.py，跑完即删
Set-Location 'F:\OpenASH2605'
$py = 'F:\OpenASH2605\.venv\Scripts\python.exe'
$names = 'full_v53dms_160k', 'full_gdn_320k', 'sft_dms160k', 'sft_gdn320k', 'grpo_dms160k', 'grpo_gdn320k', 'grpo_dms160k_c', 'grpo_gdn320k_c'
foreach ($n in $names) { Copy-Item 'ceval_sft_v53f1.json' "ceval_$n.json" -Force }
& $py -u verdict_accept.py > accept_verdict_dryrun.out 2>&1; "verdict dry-run exit=$LASTEXITCODE"
foreach ($n in $names) { Remove-Item "ceval_$n.json" -Force -ErrorAction SilentlyContinue }
"synthetic files left: " + ((Get-ChildItem -Filter 'ceval_*.json' | Where-Object { $_.Name -match '160k|320k' } | Measure-Object).Count)
Get-Content accept_verdict_dryrun.out -Encoding UTF8 | Select-Object -First 22
"DRYRUN DONE"
