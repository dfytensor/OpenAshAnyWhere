# chain_accept_dmk120k.ps1 — dmk@120k（3 epoch 底座）的验收链（Windows 原生；预注册见 REPORT_v35.md「预注册：ACCEPT-dmk120k」）
#   SFT(5000 步) → C-Eval(SFT) → GRPO(200 步, 无 KL, 池 240) → C-Eval → GRPO 续训(500 步, KL β=0.1, 扩池 ×5) → C-Eval → 判读
#   预训 C-Eval 已有（ceval_full_v53dmk_120k.json，2026-12-04 的 epoch 诊断，同一评测脚本同一口径）。配对对象 GDN@320k 复用 2026-12-01 的链结果。
$ErrorActionPreference = 'Continue'
Set-Location 'F:\OpenASH2605'
$py = 'F:\OpenASH2605\.venv\Scripts\python.exe'
$R = 'E:\OpenASH_loom\accept'
$ST = Join-Path $R 'accept_dmk120k_status.txt'
New-Item -ItemType Directory -Force -Path $R | Out-Null
function Log($s) { ("{0} {1}" -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), $s) | Out-File -FilePath $ST -Append -Encoding utf8 }
function Run($name, $argv) {
    Log "$name start"
    $log = Join-Path $R "$name.log"
    $p = Start-Process -FilePath $py -ArgumentList $argv -NoNewWindow -Wait -PassThru -RedirectStandardOutput $log -RedirectStandardError "$log.err"
    Log "$name exit=$($p.ExitCode)"
    if ($p.ExitCode -ne 0) { Log "accept-dmk120k chain FAILED at $name"; exit 1 }
}
Log "accept-dmk120k chain start (paired: dmk@120k now vs GDN@320k chain of 2026-12-01)"

$BASE = 'E:\OpenASH_loom\full_v53dmk_120k\model.pt'
$SD = "$R\sft_dmk120k\model.pt"

Run 'sft_dmk120k' @('-u', 'train_sft.py', '--arch', 'v53dmk', '--base', $BASE, '--out', "$R\sft_dmk120k")
Run 'ceval_sft_dmk120k' @('-u', 'eval_ceval.py', '--ckpt', $SD, '--arch', 'v53dmk')
Run 'grpo_dmk120k' @('-u', 'train_grpo_v53.py', '--arch', 'v53dmk', '--base', $SD, '--init', $SD, '--ref', $SD, '--steps', '200', '--beta_kl', '0', '--pool_rot', '1', '--out', "$R\grpo_dmk120k")
Run 'ceval_grpo_dmk120k' @('-u', 'eval_ceval.py', '--ckpt', "$R\grpo_dmk120k\model.pt", '--arch', 'v53dmk')
Run 'grpo_c_dmk120k' @('-u', 'train_grpo_v53.py', '--arch', 'v53dmk', '--base', $SD, '--init', "$R\grpo_dmk120k\model.pt", '--ref', $SD, '--steps', '500', '--beta_kl', '0.1', '--pool_rot', '5', '--out', "$R\grpo_dmk120k_c")
Run 'ceval_grpo_c_dmk120k' @('-u', 'eval_ceval.py', '--ckpt', "$R\grpo_dmk120k_c\model.pt", '--arch', 'v53dmk')
Run 'verdict_dmk120k' @('-u', 'verdict_accept_dmk120k.py')
Log "accept-dmk120k chain DONE"
exit 0
