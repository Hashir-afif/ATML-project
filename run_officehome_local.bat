@echo off
REM Office-Home (after PACS shard 1): build images, smoke test, then Office-Home shards 0 and 1 locally
REM (core methods, 3 seeds; 12 runs each, ~3.2 h each). Safe to re-run. Log: officehome.log
cd /d "%~dp0"
echo ===== Started %date% %time% >> officehome.log
if not exist data\officehome_images.pt .venv\Scripts\python.exe scripts\prepare_images.py --dataset officehome >> officehome.log 2>&1
echo ===== [smoke test] %time% >> officehome.log
.venv\Scripts\python.exe -m tgp.train --dataset officehome --method tgp --target clipart --backbone resnet18 --steps 60 --eval_every 60 --lam 0.1 --probe_size 128 --floor 0.0 --out_dir results\officehome_smoke >> officehome.log 2>&1 || (echo SMOKE TEST FAILED, aborting >> officehome.log & exit /b 1)
for %%S in (0 1) do (
  echo ===== [office-home shard %%S] %time% >> officehome.log
  .venv\Scripts\python.exe -u scripts\finetune_sweep.py --dataset officehome --methods erm tgp supcon_hard l2rw tgp_shuffled --configs configs\finetune_configs.json --seeds 0 1 2 --shard %%S --num_shards 5 >> officehome.log 2>&1
  .venv\Scripts\python.exe scripts\zip_shard.py --dataset officehome --methods erm tgp supcon_hard l2rw tgp_shuffled --seeds 0 1 2 --shard %%S --name officehome_shard >> officehome.log 2>&1
)
echo ===== Finished %date% %time% >> officehome.log
