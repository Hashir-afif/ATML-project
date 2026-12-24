@echo off
REM Ask the laptop run (run_fixes_night.bat) to stop cleanly after the run it is doing now.
REM Short frozen runs: ~1 min. Oracle studies (steps C, D, 5.4) stop when that study finishes.
REM To resume, double-click run_fixes_night.bat; finished runs are skipped.
cd /d "%~dp0"
type nul > PAUSE
echo Pause requested. The run stops after its current job; see the end of fixes_night.log.
