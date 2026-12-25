@echo off
REM Fine-tuned oracle: perfect signal vs noise at lambda 1 (24 runs, ~11 h, one process: the GPU is saturated).
REM Pause: pause_fixes.bat (stops after the current run). Resume: double-click this file. Log: ft_oracle.log
cd /d "%~dp0"
if exist PAUSE del PAUSE
echo ===== Started (or resumed) %date% %time% >> ft_oracle.log
.venv\Scripts\python.exe -u scripts\run_fixes.py ft_oracle >> ft_oracle.log 2>&1
if exist PAUSE (echo ===== PAUSED %date% %time% >> ft_oracle.log & exit /b 0)
.venv\Scripts\python.exe scripts\run_fixes.py ft_oracle --summary > docs\results\fixes\ft_oracle_summary.txt 2>&1
echo ===== Finished %date% %time% >> ft_oracle.log
