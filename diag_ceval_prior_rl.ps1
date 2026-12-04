# diag_ceval_prior_rl.ps1 — 诊断（非预注册）：验收链各阶段模型的字母先验分析（SFT / GRPO 200 / 续训 500），三个模型配对
Set-Location 'F:\OpenASH2605'
$py = 'F:\OpenASH2605\.venv\Scripts\python.exe'
$out = 'E:\OpenASH_loom\accept\diag_ceval_prior_rl.txt'
function Log($s) { ("{0} {1}" -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), $s) | Out-File -FilePath $out -Append -Encoding utf8 }
$stages = @(
    @('grpo_gdn320k_c', 'gdn320k', 'E:\OpenASH_loom\accept\grpo_gdn320k_c\model.pt', 'gdn'),
    @('grpo_dmk160k_c', 'dmk160k', 'E:\OpenASH_loom\accept\grpo_dmk160k_c\model.pt', 'v53dmk'),
    @('grpo_dms160k_c', 'dms160k', 'E:\OpenASH_loom\accept\grpo_dms160k_c\model.pt', 'v53dms'),
    @('grpo_gdn320k',   'gdn320k', 'E:\OpenASH_loom\accept\grpo_gdn320k\model.pt',   'gdn'),
    @('grpo_dmk160k',   'dmk160k', 'E:\OpenASH_loom\accept\grpo_dmk160k\model.pt',   'v53dmk'),
    @('grpo_dms160k',   'dms160k', 'E:\OpenASH_loom\accept\grpo_dms160k\model.pt',   'v53dms'),
    @('sft_gdn320k',    'gdn320k', 'E:\OpenASH_loom\accept\sft_gdn320k\model.pt',    'gdn'),
    @('sft_dmk160k',    'dmk160k', 'E:\OpenASH_loom\accept\sft_dmk160k\model.pt',    'v53dmk'),
    @('sft_dms160k',    'dms160k', 'E:\OpenASH_loom\accept\sft_dms160k\model.pt',    'v53dms')
)
Log "diag ceval prior (chain stages) start"
foreach ($s in $stages) {
    $name = "diagprior_$($s[0])"
    Log "$name start"
    $argv = @('-u', 'eval_ceval.py', '--ckpt', $s[2], '--arch', $s[3], '--dump_preds', "E:\OpenASH_loom\accept\preds_$($s[0])_official.json")
    $p = Start-Process -FilePath $py -ArgumentList $argv -NoNewWindow -Wait -PassThru -RedirectStandardOutput "E:\OpenASH_loom\accept\$name.log" -RedirectStandardError "E:\OpenASH_loom\accept\$name.log.err"
    Log "$name exit=$($p.ExitCode)"
}
Log "diag ceval prior (chain stages) DONE"
