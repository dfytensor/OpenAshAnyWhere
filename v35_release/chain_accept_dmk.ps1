# chain_accept_dmk.ps1 — 新旗舰 dmk@160k 的验收链（Windows 原生；预注册见 REPORT_v35.md「预注册：ACCEPT-dmk」）
#   SFT(5000 步) → C-Eval ×2（预训 / SFT）→ GRPO(200 步, 无 KL, 池 240) → C-Eval → GRPO 续训(500 步, KL β=0.1, 扩池 ×5) → C-Eval → 判读
#   配对对象 GDN@320k 走的是 2026-12-01 的同一条链（chain_accept.ps1），其四段 C-Eval 结果直接复用（配方逐项相同）。
#   任一步失败即停链。日志与 checkpoint 写 E:\OpenASH_loom\accept\。
$ErrorActionPreference = 'Continue'
Set-Location 'F:\OpenASH2605'
$py = 'F:\OpenASH2605\.venv\Scripts\python.exe'
$R = 'E:\OpenASH_loom\accept'
$ST = Join-Path $R 'accept_dmk_status.txt'
New-Item -ItemType Directory -Force -Path $R | Out-Null
function Log($s) { ("{0} {1}" -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), $s) | Out-File -FilePath $ST -Append -Encoding utf8 }
function Run($name, $argv) {
    Log "$name start"
    $log = Join-Path $R "$name.log"
    $p = Start-Process -FilePath $py -ArgumentList $argv -NoNewWindow -Wait -PassThru -RedirectStandardOutput $log -RedirectStandardError "$log.err"
    Log "$name exit=$($p.ExitCode)"
    if ($p.ExitCode -ne 0) { Log "accept-dmk chain FAILED at $name"; exit 1 }
}
Log "accept-dmk chain start (paired: dmk@160k now vs GDN@320k chain of 2026-12-01)"

$DMK = 'E:\OpenASH_loom\full_v53dmk_160k\model.pt'
$SD = "$R\sft_dmk160k\model.pt"

# ---- SFT ----
Run 'sft_dmk' @('-u', 'train_sft.py', '--arch', 'v53dmk', '--base', $DMK, '--out', "$R\sft_dmk160k")

# ---- C-Eval: 预训与 SFT ----
Run 'ceval_pre_dmk' @('-u', 'eval_ceval.py', '--ckpt', $DMK, '--arch', 'v53dmk')
Run 'ceval_sft_dmk' @('-u', 'eval_ceval.py', '--ckpt', $SD, '--arch', 'v53dmk')

# ---- GRPO 第一段：200 步，无 KL，池 = dev 240 题 ----
Run 'grpo_dmk' @('-u', 'train_grpo_v53.py', '--arch', 'v53dmk', '--base', $SD, '--init', $SD, '--ref', $SD, '--steps', '200', '--beta_kl', '0', '--pool_rot', '1', '--out', "$R\grpo_dmk160k")
Run 'ceval_grpo_dmk' @('-u', 'eval_ceval.py', '--ckpt', "$R\grpo_dmk160k\model.pt", '--arch', 'v53dmk')

# ---- GRPO 续训：+500 步，KL β=0.1（锚定 SFT 策略），提示轮转扩池 ×5 ----
Run 'grpo_c_dmk' @('-u', 'train_grpo_v53.py', '--arch', 'v53dmk', '--base', $SD, '--init', "$R\grpo_dmk160k\model.pt", '--ref', $SD, '--steps', '500', '--beta_kl', '0.1', '--pool_rot', '5', '--out', "$R\grpo_dmk160k_c")
Run 'ceval_grpo_c_dmk' @('-u', 'eval_ceval.py', '--ckpt', "$R\grpo_dmk160k_c\model.pt", '--arch', 'v53dmk')

# ---- 判读（阶段名带 _dmk，不覆盖 dms 链留下的 verdict.log）----
Run 'verdict_dmk' @('-u', 'verdict_accept_dmk.py')
Log "accept-dmk chain DONE"
exit 0
