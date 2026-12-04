# diag_ceval_epochs.ps1 — 诊断（非预注册）：预训 C-Eval 在 3 epoch 的 dmk@120k / dms@120k / GDN@240k 与 2 epoch 的 dmk@80k 上
#   目的：RL 之前 dmk 在 C-Eval 上落后 GDN（−3.4pp），是移位写入带来的，还是第 4 个 epoch 过拟合带来的？
Set-Location 'F:\OpenASH2605'
$py = 'F:\OpenASH2605\.venv\Scripts\python.exe'
$out = 'E:\OpenASH_loom\accept\diag_ceval_epochs.txt'
function Log($s) { ("{0} {1}" -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), $s) | Out-File -FilePath $out -Append -Encoding utf8 }
$jobs = @(
    @('diag_ceval_dmk120k', @('-u', 'eval_ceval.py', '--ckpt', 'E:\OpenASH_loom\full_v53dmk_120k\model.pt', '--arch', 'v53dmk')),
    @('diag_ceval_dms120k', @('-u', 'eval_ceval.py', '--ckpt', 'E:\OpenASH_loom\full_v53dms_120k\model.pt', '--arch', 'v53dms')),
    @('diag_ceval_gdn240k', @('-u', 'eval_ceval.py', '--ckpt', 'E:\OpenASH_loom\full_gdn_240k\model.pt',   '--arch', 'gdn')),
    @('diag_ceval_dmk80k',  @('-u', 'eval_ceval.py', '--ckpt', 'E:\OpenASH_loom\full_v53dmk_80k\model.pt',  '--arch', 'v53dmk'))
)
Log "diag start"
foreach ($j in $jobs) {
    Log "$($j[0]) start"
    $p = Start-Process -FilePath $py -ArgumentList $j[1] -NoNewWindow -Wait -PassThru -RedirectStandardOutput "E:\OpenASH_loom\accept\$($j[0]).log" -RedirectStandardError "E:\OpenASH_loom\accept\$($j[0]).log.err"
    Log "$($j[0]) exit=$($p.ExitCode)"
}
Log "diag DONE"
