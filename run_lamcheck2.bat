@echo off
REM Night run (~6 h). Safe to re-run: finished runs are skipped. Log: lamcheck2.log
REM   1. tests
REM   2. SupCon and PCL at their frozen-stage lambda (0.25), seed 0 -> results\finetune_resnet18  (~2.8 h incl. step 3)
REM   3. L2RW, SupCon, PCL at lambda 0.1, seed 0                   -> results\finetune_lam0p1
REM   4. pick lambda on source val                                -> configs\finetune_configs.json
REM   5. seed 0 for TGP's ablations (lambda 0.1)                  (~2.2 h)
REM   6. table                                                    -> results\finetune_resnet18\summary.txt
cd /d "%~dp0"
echo ===== Started %date% %time% >> lamcheck2.log
.venv\Scripts\python.exe -m pytest tests -q -p no:warnings >> lamcheck2.log 2>&1 || (echo TESTS FAILED, aborting >> lamcheck2.log & exit /b 1)
echo ===== [step 2] supcon/pcl at frozen-stage lambda %time% >> lamcheck2.log
.venv\Scripts\python.exe -u scripts\finetune_sweep.py --configs configs\finetune_configs.json --seeds 0 --methods supcon pcl >> lamcheck2.log 2>&1
echo ===== [step 3] l2rw/supcon/pcl at lambda 0.1 %time% >> lamcheck2.log
.venv\Scripts\python.exe -u scripts\finetune_sweep.py --configs configs\lamcheck2_configs.json --seeds 0 --methods l2rw supcon pcl --out_dir results\finetune_lam0p1 >> lamcheck2.log 2>&1
echo ===== [step 4] select lambda %time% >> lamcheck2.log
.venv\Scripts\python.exe scripts\select_finetune_lambda.py --methods l2rw supcon pcl --base configs\finetune_configs.json >> lamcheck2.log 2>&1
echo ===== [step 5] seed 0 for TGP ablations %time% >> lamcheck2.log
.venv\Scripts\python.exe -u scripts\finetune_sweep.py --configs configs\finetune_configs.json --seeds 0 --methods tgp_shuffled tgp_samedomain >> lamcheck2.log 2>&1
.venv\Scripts\python.exe scripts\aggregate.py --results results\finetune_resnet18 > results\finetune_resnet18\summary.txt 2>&1
echo ===== Finished %date% %time% >> lamcheck2.log
