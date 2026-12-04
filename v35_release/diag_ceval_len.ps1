# diag_ceval_len.ps1 — 诊断（非预注册）：C-Eval 差距是否随提示长度变化
#   同一套 val 1250 题，三个模型配对：官方口径（全部 dev 样例、截到 1500）已有；这里跑训练长度以内的三种：
#   0-shot @384、1-shot @384、2-shot @768。输出文件名带后缀，不覆盖官方结果。
Set-Location 'F:\OpenASH2605'
$py = 'F:\OpenASH2605\.venv\Scripts\python.exe'
$out = 'E:\OpenASH_loom\accept\diag_ceval_len.txt'
function Log($s) { ("{0} {1}" -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), $s) | Out-File -FilePath $out -Append -Encoding utf8 }
$models = @(
    @('gdn320k', 'E:\OpenASH_loom\full_gdn_320k\model.pt',   'gdn'),
    @('dmk160k', 'E:\OpenASH_loom\full_v53dmk_160k\model.pt', 'v53dmk'),
    @('dms160k', 'E:\OpenASH_loom\full_v53dms_160k\model.pt', 'v53dms')
)
$settings = @(@(0, 384), @(1, 384), @(2, 768))
Log "diag ceval len start"
foreach ($s in $settings) {
    foreach ($m in $models) {
        $name = "diaglen_$($m[0])_s$($s[0])_l$($s[1])"
        Log "$name start"
        $argv = @('-u', 'eval_ceval.py', '--ckpt', $m[1], '--arch', $m[2], '--shots', "$($s[0])", '--max_len', "$($s[1])")
        $p = Start-Process -FilePath $py -ArgumentList $argv -NoNewWindow -Wait -PassThru -RedirectStandardOutput "E:\OpenASH_loom\accept\$name.log" -RedirectStandardError "E:\OpenASH_loom\accept\$name.log.err"
        Log "$name exit=$($p.ExitCode)"
    }
}
Log "diag ceval len DONE"
