@echo off
REM Night run. Safe to re-run: every step skips work that is already finished. Log: overnight.log
REM   1. unit tests
REM   2. oracle study (does source-probe utility predict target utility?)  -> results\oracle\summary.txt
REM   3. frozen-backbone pipeline; only the new L2RW baseline actually runs -> results\final\summary.txt
REM   4. fine-tuned ResNet-18 pilot: seed 0, 4 folds, 5 key methods (~5.5 h) -> results\finetune_resnet18\
cd /d "%~dp0"
echo ===== Started %date% %time% >> overnight.log
.venv\Scripts\python.exe -m pytest tests -q -p no:warnings >> overnight.log 2>&1 || (echo TESTS FAILED, aborting >> overnight.log & exit /b 1)

echo ===== [step 2] oracle study %time% >> overnight.log
if not exist results\oracle\summary.txt .venv\Scripts\python.exe -u scripts\oracle_study.py >> overnight.log 2>&1

echo ===== [step 3] frozen pipeline + L2RW %time% >> overnight.log
.venv\Scripts\python.exe -u scripts\overnight.py >> overnight.log 2>&1

echo ===== [step 4] fine-tune pilot %time% >> overnight.log
.venv\Scripts\python.exe -u scripts\finetune_sweep.py --seeds 0 --methods erm tgp supcon_hard l2rw tgp_shuffled >> overnight.log 2>&1
.venv\Scripts\python.exe scripts\aggregate.py --results results\finetune_resnet18 > results\finetune_resnet18\summary.txt 2>&1

echo ===== Finished %date% %time% >> overnight.log
