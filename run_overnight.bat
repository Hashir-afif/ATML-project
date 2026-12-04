@echo off
REM Overnight experiment: tuning on source val -> final 7-method comparison -> results/final/summary.txt
REM Safe to re-run: finished runs are skipped. Log: overnight.log
cd /d "%~dp0"
echo Started %date% %time% >> overnight.log
.venv\Scripts\python.exe -m pytest tests -q -p no:warnings >> overnight.log 2>&1 || (echo TESTS FAILED, aborting >> overnight.log & exit /b 1)
.venv\Scripts\python.exe -u scripts\overnight.py %* >> overnight.log 2>&1
echo Finished %date% %time% >> overnight.log
