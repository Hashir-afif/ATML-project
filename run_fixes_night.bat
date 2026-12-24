@echo off
REM Corrected frozen experiments (CLAUDE_CODE_INSTRUCTIONS.md section 4) + fine-tuned oracle study (5.4).
REM Order follows the instructions; if time runs short, I and then H are the ones to drop.
REM Every step skips finished work, so it is safe to stop and re-run. Log: fixes_night.log
cd /d "%~dp0"
set PY=.venv\Scripts\python.exe
echo ===== Started %date% %time% >> fixes_night.log
%PY% -m pytest tests -q -p no:warnings >> fixes_night.log 2>&1 || (echo TESTS FAILED, aborting >> fixes_night.log & exit /b 1)

echo ===== [C] oracle, fixed probe + sampling %time% >> fixes_night.log
if not exist results\oracle_fixed\all\summary.txt %PY% -u scripts\oracle_study.py --probe_holdout 0.2 --fix_sampling --checkpoints 100 500 1000 1500 2000 3000 --out results\oracle_fixed\all >> fixes_night.log 2>&1
echo ===== [D] oracle, + denominator neg %time% >> fixes_night.log
if not exist results\oracle_fixed\neg\summary.txt %PY% -u scripts\oracle_study.py --probe_holdout 0.2 --fix_sampling --denominator neg --checkpoints 100 500 1000 1500 2000 3000 --out results\oracle_fixed\neg >> fixes_night.log 2>&1

echo ===== [E] tune %time% >> fixes_night.log
%PY% -u scripts\run_fixes.py tune >> fixes_night.log 2>&1
if not exist results\fixes\lambdas.json (echo NO lambdas.json, stopping >> fixes_night.log & exit /b 1)
echo ===== [F] oracle headroom %time% >> fixes_night.log
%PY% -u scripts\run_fixes.py oracle >> fixes_night.log 2>&1
echo ===== [G] core corrected comparison %time% >> fixes_night.log
%PY% -u scripts\run_fixes.py core >> fixes_night.log 2>&1

echo ===== [5.4] fine-tuned oracle study, sketch first %time% >> fixes_night.log
if not exist results\oracle_finetuned\sketch\summary.txt %PY% -u scripts\oracle_study.py --backbone resnet18 --probe_holdout 0.2 --fix_sampling --denominator neg --lam 0.25 --seeds 0 --checkpoints 250 1000 2500 5000 --targets sketch --out results\oracle_finetuned\sketch >> fixes_night.log 2>&1

echo ===== [H] corrupt %time% >> fixes_night.log
%PY% -u scripts\run_fixes.py corrupt >> fixes_night.log 2>&1
echo ===== [I] original %time% >> fixes_night.log
%PY% -u scripts\run_fixes.py original >> fixes_night.log 2>&1

echo ===== [5.4] fine-tuned oracle study, other targets %time% >> fixes_night.log
if not exist results\oracle_finetuned\rest\summary.txt %PY% -u scripts\oracle_study.py --backbone resnet18 --probe_holdout 0.2 --fix_sampling --denominator neg --lam 0.25 --seeds 0 --checkpoints 250 1000 2500 5000 --targets art_painting cartoon photo --out results\oracle_finetuned\rest >> fixes_night.log 2>&1
echo ===== Finished %date% %time% >> fixes_night.log
