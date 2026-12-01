# smoke_accept.ps1 — 验收链发射前冒烟（Windows 原生）：SFT 20 步 ×2、GRPO 2 步 ×2、C-Eval 1 次；产物进 _smoke 目录
Set-Location 'F:\OpenASH2605'
$py = 'F:\OpenASH2605\.venv\Scripts\python.exe'
$S = 'E:\OpenASH_loom\accept\_smoke'
New-Item -ItemType Directory -Force -Path $S | Out-Null
& $py -u train_sft.py --arch v53dms --base E:\OpenASH_loom\full_v53dms_160k\model.pt --out "$S\sft_dms" --steps 20 --eval_every 10 > "$S\sft_dms.log" 2>&1; "sft_dms exit=$LASTEXITCODE"
& $py -u train_sft.py --arch gdn --base E:\OpenASH_loom\full_gdn_320k\model.pt --out "$S\sft_gdn" --steps 20 --eval_every 10 > "$S\sft_gdn.log" 2>&1; "sft_gdn exit=$LASTEXITCODE"
& $py -u train_grpo_v53.py --arch v53dms --base "$S\sft_dms\model.pt" --init "$S\sft_dms\model.pt" --ref "$S\sft_dms\model.pt" --steps 2 --beta_kl 0 --pool_rot 1 --out "$S\grpo_dms" > "$S\grpo_dms.log" 2>&1; "grpo_dms exit=$LASTEXITCODE"
& $py -u train_grpo_v53.py --arch gdn --base "$S\sft_gdn\model.pt" --init "$S\sft_gdn\model.pt" --ref "$S\sft_gdn\model.pt" --steps 2 --beta_kl 0 --pool_rot 1 --out "$S\grpo_gdn" > "$S\grpo_gdn.log" 2>&1; "grpo_gdn exit=$LASTEXITCODE"
& $py -u eval_ceval.py --ckpt "$S\sft_dms\model.pt" --arch v53dms > "$S\ceval_dms.log" 2>&1; "ceval_dms exit=$LASTEXITCODE"
"=== key lines ==="
foreach ($n in 'sft_dms', 'sft_gdn') { Get-Content "$S\$n.log" | Where-Object { $_ -match "sft windows|base loaded|DRIFT|sft\] step|sft val|done|Error|Traceback" } | ForEach-Object { "$n : $_" } }
foreach ($n in 'grpo_dms', 'grpo_gdn') { Get-Content "$S\$n.log" | Where-Object { $_ -match "dev pool|loaded clean|DRIFT|\[step|done|Error|Traceback" } | ForEach-Object { "$n : $_" } }
Get-Content "$S\ceval_dms.log" | Where-Object { $_ -match "letter token|running acc|C-Eval|total:|saved|Error|Traceback|DRIFT" } | ForEach-Object { "ceval : $_" }
"SMOKE DONE"
