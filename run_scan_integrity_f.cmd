@echo off
rem run_scan_integrity_f.cmd - full CRC scan of every .pt under F:\OpenASH2605 (read-only); also backs up the acceptance-chain checkpoints to F:
cd /d F:\OpenASH2605
.venv\Scripts\python.exe -u scan_integrity_f.py > scan_integrity_f.out 2>&1
echo exit=%ERRORLEVEL%
