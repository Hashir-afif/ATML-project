@echo off
REM Night run (~3 h): the last missing fine-tuned shard (shard 1, 13 runs, seeds 1-2), then the final
REM 3-seed tables. Safe to re-run: finished runs are skipped. Log: shard1.log
cd /d "%~dp0"
echo ===== Started %date% %time% >> shard1.log
.venv\Scripts\python.exe -m pytest tests -q -p no:warnings >> shard1.log 2>&1 || (echo TESTS FAILED, aborting >> shard1.log & exit /b 1)
echo ===== [step 2] shard 1 runs %time% >> shard1.log
.venv\Scripts\python.exe -u scripts\finetune_sweep.py --configs configs\finetune_configs.json --seeds 1 2 --shard 1 --num_shards 5 >> shard1.log 2>&1
echo ===== [step 3] zip shard 1 %time% >> shard1.log
.venv\Scripts\python.exe scripts\zip_shard.py --shard 1 >> shard1.log 2>&1
echo ===== [step 4] final tables %time% >> shard1.log
.venv\Scripts\python.exe scripts\final_table.py >> shard1.log 2>&1
.venv\Scripts\python.exe scripts\final_table.py --results results\final --out docs\results\frozen_final_table.md >> shard1.log 2>&1
.venv\Scripts\python.exe scripts\aggregate.py --results results\finetune_resnet18 > results\finetune_resnet18\summary.txt 2>&1
echo ===== Finished %date% %time% >> shard1.log
