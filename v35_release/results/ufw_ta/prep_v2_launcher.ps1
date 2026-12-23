# prep_v2.ps1 (temp; background; CPU only) - re-tokenize UFW-zh shards with OpenASHVoc2 'u16' (same output format as the
#   legacy pipeline), register token-file hashes, and build the BPB set with the new tokenizer's ids.
$ErrorActionPreference = 'Continue'
$log = 'C:\Users\Administrator\AppData\Local\Temp\opencode\prep_v2.out'
function L($s) { ("{0} {1}" -f (Get-Date -Format 'HH:mm:ss'), $s) | Out-File -FilePath $log -Append -Encoding utf8 }
$v2 = 'F:\OpenASH2605\openashvoc2'
New-Item -ItemType Directory -Path 'F:\OpenASH_data\ufw_zh_tokens_v2' -Force | Out-Null
L 'start: OpenASHVoc2 u16 tokenization of shards 1..10'
# pin a copy of the tokenizer artifacts (so the token files always have a matching, hash-recorded tokenizer)
$pin = 'F:\OpenASH_data\ufw_zh_tokens_v2\_tokenizer_u16'
if (-not (Test-Path $pin)) { New-Item -ItemType Directory -Path $pin -Force | Out-Null; Copy-Item "$v2\artifacts\u16\*" $pin -Recurse -Force }
$shas = Get-ChildItem $pin -File | Sort-Object Name | ForEach-Object { '{0}  {1}' -f (Get-FileHash $_.FullName -Algorithm SHA256).Hash.ToLower(), $_.Name }
$shas | Set-Content -Path "$pin\SHA256SUMS.txt" -Encoding ASCII
L ("pinned tokenizer u16: " + (($shas | ForEach-Object { ($_ -split '\s+')[1] + '=' + ($_ -split '\s+')[0].Substring(0, 8) }) -join ' '))
$o = & "$v2\.venv\Scripts\python.exe" -X utf8 "$v2\scripts\tokenize_corpus2.py" --artifact $pin --src 'F:\OpenASH_data\ultrafineweb_zh' --prefix 'ultrafineweb-zh-part-' --first 1 --last 10 --out 'F:\OpenASH_data\ufw_zh_tokens_v2' --workers 16 --log "$log.tok" 2>&1
$rc = $LASTEXITCODE
L ("tokenize_corpus2 rc={0} {1}" -f $rc, ((($o | Select-String -Pattern 'DONE').Line) -join ' | '))
if ($rc -ne 0) { foreach ($l_ in ($o | Select-Object -Last 25)) { L ("    " + ($l_ -replace '[^\x20-\x7E]', '?')) }; L 'TOKENIZE V2 FAILED'; exit 1 }
$h = & 'F:\OpenASH2605\.venv\Scripts\python.exe' 'F:\OpenASH2605\hash_token_files.py' --dir 'F:\OpenASH_data\ufw_zh_tokens_v2' 2>&1
L ("hash registration rc={0} {1}" -f $LASTEXITCODE, ((($h | Select-Object -Last 1).Line)))
$b = & "$v2\.venv\Scripts\python.exe" -X utf8 'C:\Users\Administrator\AppData\Local\Temp\opencode\make_bpb_set_v2.py' --artifact $pin 2>&1
L ("bpb set v2 rc={0} {1}" -f $LASTEXITCODE, ((($b | Select-Object -Last 6) -join ' | ')))
L 'done'
