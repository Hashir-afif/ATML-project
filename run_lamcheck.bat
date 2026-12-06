@echo off
REM Fine-tuning lambda check: TGP and SupCon-hard at lambda 0.1, seed 0, 4 folds (~2 h), then pick
REM lambda on source val -> configs\finetune_configs.json. Safe to re-run. Log: lamcheck.log
cd /d "%~dp0"
echo ===== Started %date% %time% >> lamcheck.log
.venv\Scripts\python.exe -m pytest tests -q -p no:warnings >> lamcheck.log 2>&1 || (echo TESTS FAILED, aborting >> lamcheck.log & exit /b 1)
.venv\Scripts\python.exe -u scripts\finetune_sweep.py --configs configs\lamcheck_configs.json --seeds 0 --methods tgp supcon_hard --out_dir results\finetune_lam0p1 >> lamcheck.log 2>&1
.venv\Scripts\python.exe scripts\select_finetune_lambda.py >> lamcheck.log 2>&1
echo ===== Finished %date% %time% >> lamcheck.log
