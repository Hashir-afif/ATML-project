"""Kaggle script kernel (T4 x2, private): features on both GPUs, then the experiments.

Input: private dataset with headroom_code.tar (the headroom/ folder) and <name>_pairs.parquet.
Everything is written to /kaggle/working as it is produced, so a stopped session keeps its finished parts.
"""
import glob
import os
import shutil
import subprocess
import sys
import tarfile

NAME, MAX_MINUTES = "shp", 35
OUT = "/kaggle/working"
WORK = "/tmp/work"
os.makedirs(f"{WORK}/headroom", exist_ok=True)
hit = glob.glob("/kaggle/input/**/headroom/core.py", recursive=True)
if hit:
    shutil.copytree(os.path.dirname(hit[0]), f"{WORK}/headroom", dirs_exist_ok=True)
else:
    tarfile.open(glob.glob("/kaggle/input/**/headroom_code.tar", recursive=True)[0]).extractall(WORK)
os.makedirs(f"{OUT}/cache", exist_ok=True)
shutil.copy(glob.glob(f"/kaggle/input/**/{NAME}_pairs.parquet", recursive=True)[0], f"{OUT}/cache/")
env = dict(os.environ, HEADROOM_CACHE=f"{OUT}/cache", HEADROOM_OUT=f"{OUT}/results", TOKENIZERS_PARALLELISM="false")


def sh(*cmd, check=True):
    print("\n$ " + " ".join(cmd), flush=True)
    return subprocess.run([sys.executable, "-u", *cmd], cwd=WORK, env=env, check=check)


subprocess.run(["nvidia-smi", "-L"])
sh("-c", "import torch, transformers; print('torch', torch.__version__, 'transformers', transformers.__version__, torch.cuda.device_count(), 'GPUs')")
sh("-m", "pytest", "headroom/tests", "-q", "-p", "no:warnings")
gpus = int(subprocess.run([sys.executable, "-c", "import torch; print(torch.cuda.device_count())"], capture_output=True, text=True).stdout)
procs = [subprocess.Popen([sys.executable, "-u", "-m", "headroom.features", NAME, "--part", f"{i}/{gpus}", "--device", f"cuda:{i}",
                           "--max_minutes", str(MAX_MINUTES)], cwd=WORK, env=env) for i in range(gpus)]
if any([p.wait() for p in procs]):
    raise SystemExit("feature extraction failed or was over the time limit")
sh("-m", "headroom.features", NAME, "--assemble")
shutil.rmtree(f"{OUT}/cache/{NAME}_chunks")
sh("-m", "headroom.experiments", NAME, "--smoke")
sh("-m", "headroom.report", NAME, "--smoke")
sh("-m", "headroom.experiments", NAME)
sh("-m", "headroom.report", NAME)
print("ALL DONE", flush=True)
