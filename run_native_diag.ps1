# run_native_diag.ps1 — 由 diag_recall.py 生成 Windows 原生版（数据直接取自 F: 源 zip，全量 CRC；模型在 Windows 栈上算）并运行
Set-Location 'F:\OpenASH2605'
$src = Get-Content diag_recall.py -Raw -Encoding UTF8
$src = $src.Replace("sys.path.insert(0, '/mnt/f/OpenASH2605')", "sys.path.insert(0, r'F:\OpenASH2605')")
$src = $src.Replace("from fastdata import load_stream", "sys.path.insert(0, r'F:\OpenASH2605')")
$src = $src.Replace("stream = load_stream('/mnt/f/OpenASH2605/minimind_data/pretrain_cached_1270238_384.pt').cuda()", "DATA = r'F:\OpenASH2605\minimind_data\pretrain_cached_1270238_384.pt'`r`nassert_zip_integrity(DATA, 'training data cache (source zip, native)')`r`nstream = torch.cat([d.long() for d in torch.load(DATA, map_location='cpu', weights_only=True)]).cuda()")
$src = $src.Replace("'/mnt/e/OpenASH_loom/full_v53dms_160k/model.pt'", "r'E:\OpenASH_loom\full_v53dms_160k\model.pt'")
$src = $src.Replace("'/mnt/e/OpenASH_loom/full_gdn_320k/model.pt'", "r'E:\OpenASH_loom\full_gdn_320k\model.pt'")
$src = $src.Replace("'/mnt/f/OpenASH2605/diag_recall.json'", "r'F:\OpenASH2605\diag_recall.json'")
[System.IO.File]::WriteAllText('F:\OpenASH2605\diag_recall_native.py', $src, (New-Object System.Text.UTF8Encoding($false)))
cmd /c ".venv\Scripts\python.exe -u diag_recall_native.py > diag_recall_native.out 2>&1"
"native diag exit=$LASTEXITCODE"
