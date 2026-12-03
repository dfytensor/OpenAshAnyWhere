@echo off
rem run_native_env_dmk.cmd - native environment gate for dmk@160k (cmd redirection keeps UTF-8)
cd /d F:\OpenASH2605
.venv\Scripts\python.exe -u check_native_env_dmk.py > check_native_env_dmk.out 2>&1
echo exit=%ERRORLEVEL%
