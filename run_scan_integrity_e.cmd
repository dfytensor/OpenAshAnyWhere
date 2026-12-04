@echo off
rem run_scan_integrity_e.cmd - full CRC scan of every checkpoint / cache under E:\OpenASH_loom and the 11-26 backup (read-only)
cd /d F:\OpenASH2605
.venv\Scripts\python.exe -u scan_integrity_e.py > scan_integrity_e.out 2>&1
echo exit=%ERRORLEVEL%
