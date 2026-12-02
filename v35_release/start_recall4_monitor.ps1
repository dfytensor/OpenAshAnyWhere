# start_recall4_monitor.ps1 — 创建 RECALL-4 放行标记（预注册已提交推送 0b0630c），并启动监督循环（每 5 分钟调用一次监督脚本）
Set-Location 'F:\OpenASH2605'
$go = 'E:\OpenASH_loom\RECALL4_GO'
$committed = (git log --oneline -3) -join ' '
if ($committed -notmatch '0b0630c') { throw 'pre-registration commit 0b0630c not found in the last 3 commits - refusing to create the go marker' }
"RECALL4 GO — created $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') after pre-registration commit 0b0630c (REPORT_v35.md, 预注册：RECALL-4 筛选)" | Set-Content -Path $go -Encoding UTF8
"marker: $(Get-Content $go -Raw)"
