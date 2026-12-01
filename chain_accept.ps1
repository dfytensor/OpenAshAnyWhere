# chain_accept.ps1 — 新旗舰 dms@160k 与 GDN@320k 的配对验收链（Windows 原生；预注册见 REPORT_v35.md「预注册：ACCEPT-终局」）
#   SFT(5000 步) ×2 → C-Eval ×4（预训 / SFT）→ GRPO(200 步, 无 KL, 池 240) ×2 → C-Eval ×2
#   → GRPO 续训(500 步, KL β=0.1, 扩池 ×5) ×2 → C-Eval ×2 → 判读
#   两个模型走完全相同的配方；任一步失败即停链。日志与 checkpoint 写 E:\OpenASH_loom\accept\。
$ErrorActionPreference = 'Continue'
Set-Location 'F:\OpenASH2605'
$py = 'F:\OpenASH2605\.venv\Scripts\python.exe'
$R = 'E:\OpenASH_loom\accept'
$ST = Join-Path $R 'accept_status.txt'
New-Item -ItemType Directory -Force -Path $R | Out-Null
function Log($s) { ("{0} {1}" -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), $s) | Out-File -FilePath $ST -Append -Encoding utf8 }
function Run($name, $argv) {
    Log "$name start"
    $log = Join-Path $R "$name.log"
    $p = Start-Process -FilePath $py -ArgumentList $argv -NoNewWindow -Wait -PassThru -RedirectStandardOutput $log -RedirectStandardError "$log.err"
    Log "$name exit=$($p.ExitCode)"
    if ($p.ExitCode -ne 0) { Log "accept chain FAILED at $name"; exit 1 }
}
Log "accept chain start (paired: dms@160k vs GDN@320k)"

$DMS = 'E:\OpenASH_loom\full_v53dms_160k\model.pt'
$GDN = 'E:\OpenASH_loom\full_gdn_320k\model.pt'
$SD = "$R\sft_dms160k\model.pt"
$SG = "$R\sft_gdn320k\model.pt"

# ---- SFT ----
Run 'sft_dms' @('-u', 'train_sft.py', '--arch', 'v53dms', '--base', $DMS, '--out', "$R\sft_dms160k")
Run 'sft_gdn' @('-u', 'train_sft.py', '--arch', 'gdn',    '--base', $GDN, '--out', "$R\sft_gdn320k")

# ---- C-Eval: 预训与 SFT ----
Run 'ceval_pre_dms' @('-u', 'eval_ceval.py', '--ckpt', $DMS, '--arch', 'v53dms')
Run 'ceval_pre_gdn' @('-u', 'eval_ceval.py', '--ckpt', $GDN, '--arch', 'gdn')
Run 'ceval_sft_dms' @('-u', 'eval_ceval.py', '--ckpt', $SD, '--arch', 'v53dms')
Run 'ceval_sft_gdn' @('-u', 'eval_ceval.py', '--ckpt', $SG, '--arch', 'gdn')

# ---- GRPO 第一段：200 步，无 KL，池 = dev 240 题 ----
Run 'grpo_dms' @('-u', 'train_grpo_v53.py', '--arch', 'v53dms', '--base', $SD, '--init', $SD, '--ref', $SD, '--steps', '200', '--beta_kl', '0', '--pool_rot', '1', '--out', "$R\grpo_dms160k")
Run 'grpo_gdn' @('-u', 'train_grpo_v53.py', '--arch', 'gdn',    '--base', $SG, '--init', $SG, '--ref', $SG, '--steps', '200', '--beta_kl', '0', '--pool_rot', '1', '--out', "$R\grpo_gdn320k")
Run 'ceval_grpo_dms' @('-u', 'eval_ceval.py', '--ckpt', "$R\grpo_dms160k\model.pt", '--arch', 'v53dms')
Run 'ceval_grpo_gdn' @('-u', 'eval_ceval.py', '--ckpt', "$R\grpo_gdn320k\model.pt", '--arch', 'gdn')

# ---- GRPO 续训：+500 步，KL β=0.1（锚定 SFT 策略），提示轮转扩池 ×5 ----
Run 'grpo_c_dms' @('-u', 'train_grpo_v53.py', '--arch', 'v53dms', '--base', $SD, '--init', "$R\grpo_dms160k\model.pt", '--ref', $SD, '--steps', '500', '--beta_kl', '0.1', '--pool_rot', '5', '--out', "$R\grpo_dms160k_c")
Run 'grpo_c_gdn' @('-u', 'train_grpo_v53.py', '--arch', 'gdn',    '--base', $SG, '--init', "$R\grpo_gdn320k\model.pt", '--ref', $SG, '--steps', '500', '--beta_kl', '0.1', '--pool_rot', '5', '--out', "$R\grpo_gdn320k_c")
Run 'ceval_grpo_c_dms' @('-u', 'eval_ceval.py', '--ckpt', "$R\grpo_dms160k_c\model.pt", '--arch', 'v53dms')
Run 'ceval_grpo_c_gdn' @('-u', 'eval_ceval.py', '--ckpt', "$R\grpo_gdn320k_c\model.pt", '--arch', 'gdn')

# ---- 判读（用 Start-Process 原样重定向：PowerShell 的 > 会按 GBK 解码子进程的 UTF-8 输出，中文变乱码）----
Run 'verdict' @('-u', 'verdict_accept.py')
Log "accept chain DONE"
exit 0
