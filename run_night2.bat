@echo off
REM Night of 24-25 Dec: lamsweep, shortcut, badpairs, then fine-tuned oracle, corrupt, original, rest of core.
REM Pause: pause_fixes.bat. Resume: double-click this file. Log: night2.log
cd /d "%~dp0"
.venv\Scripts\python.exe -u scripts\night2.py
