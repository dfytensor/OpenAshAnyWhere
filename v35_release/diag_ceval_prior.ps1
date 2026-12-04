# diag_ceval_prior.ps1 — 诊断（非预注册）：预训模型的 C-Eval 成绩有多少来自"选项字母先验"
#   对 GDN@320k / dmk@160k / dms@160k 各跑官方口径与 0-shot @384，并保存逐题预测；随后用 analyze_preds.py 汇总。
Set-Location 'F:\OpenASH2605'
$py = 'F:\OpenASH2605\.venv\Scripts\python.exe'
$out = 'E:\OpenASH_loom\accept\diag_ceval_prior.txt'
function Log($s) { ("{0} {1}" -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), $s) | Out-File -FilePath $out -Append -Encoding utf8 }
$models = @(
    @('gdn320k', 'E:\OpenASH_loom\full_gdn_320k\model.pt',   'gdn'),
    @('dmk160k', 'E:\OpenASH_loom\full_v53dmk_160k\model.pt', 'v53dmk'),
    @('dms160k', 'E:\OpenASH_loom\full_v53dms_160k\model.pt', 'v53dms')
)
Log "diag ceval prior start"
foreach ($s in @(@(-1, 1500, 'official'), @(0, 384, 's0'))) {
    foreach ($m in $models) {
        $name = "diagprior_$($m[0])_$($s[2])"
        Log "$name start"
        $argv = @('-u', 'eval_ceval.py', '--ckpt', $m[1], '--arch', $m[2], '--shots', "$($s[0])", '--max_len', "$($s[1])",
                  '--dump_preds', "E:\OpenASH_loom\accept\preds_$($m[0])_$($s[2]).json")
        $p = Start-Process -FilePath $py -ArgumentList $argv -NoNewWindow -Wait -PassThru -RedirectStandardOutput "E:\OpenASH_loom\accept\$name.log" -RedirectStandardError "E:\OpenASH_loom\accept\$name.log.err"
        Log "$name exit=$($p.ExitCode)"
    }
}
Log "diag ceval prior DONE"
