"""Run one shard of the 'confirm' experiment on Kaggle: python kaggle/run_confirm.py --shard N   (N = 0..4)

Installs what is missing, builds the PACS images, runs the tests, trains the shard's 12 runs on every GPU it finds, checks
the results and writes confirm_shard_N.zip. Finished runs are skipped, so the same command continues a stopped session.
"""
import argparse
import glob
import os
import subprocess
import sys
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SHARDS = 5


def sh(*cmd):
    print("\n$ python " + " ".join(cmd), flush=True)
    subprocess.run([sys.executable, "-u", *cmd], cwd=ROOT, check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, required=True, choices=range(SHARDS))
    ap.add_argument("--out", default="/kaggle/working" if os.path.isdir("/kaggle/working") else ROOT)
    a = ap.parse_args()
    import torch
    gpus = torch.cuda.device_count()
    if not gpus:
        raise SystemExit("No GPU. In the notebook: Settings -> Accelerator -> GPU T4 x2, then run again.")
    print(f"shard {a.shard} on {gpus} x {torch.cuda.get_device_name(0)}")
    if "T4" not in torch.cuda.get_device_name(0):
        print("WARNING: every other shard uses a T4. Please switch to T4: results differ slightly between GPU types.")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements.txt"], cwd=ROOT, check=True)
    if not os.path.exists(os.path.join(ROOT, "data", "pacs_images.pt")):
        sh("scripts/prepare_images.py")
    sh("-m", "pytest", "tests", "-q", "-p", "no:warnings")
    base = os.path.join(a.out, "fixes")
    # with g GPUs the shard's jobs i::5 are split into (i + 5k)::(5g), one process per GPU
    procs = []
    for k in range(gpus):
        log = open(os.path.join(a.out, f"confirm_shard_{a.shard}_gpu{k}.log"), "a")
        cmd = [sys.executable, "-u", "scripts/run_fixes.py", "confirm", "--base", base, "--shard", f"{a.shard + SHARDS * k}/{SHARDS * gpus}"]
        procs.append(subprocess.Popen(cmd, cwd=ROOT, env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(k)), stdout=log, stderr=subprocess.STDOUT))
    print(f"training with {gpus} processes, about {4 / gpus:.0f} hours; progress is in confirm_shard_{a.shard}_gpu*.log", flush=True)
    codes = [p.wait() for p in procs]
    files = [p for p in glob.glob(os.path.join(base, "confirm", "**", "*"), recursive=True) if os.path.isfile(p)]
    n = sum(p.endswith("result.json") for p in files)
    path = os.path.join(a.out, f"confirm_shard_{a.shard}.zip")
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for p in files:
            z.write(p, "results/fixes/" + os.path.relpath(p, base).replace(os.sep, "/"))
    print(f"\n{n} of 12 runs finished, exit codes {codes}\nwrote {path}")
    if n != 12:
        for p in glob.glob(os.path.join(a.out, f"confirm_shard_{a.shard}_gpu*.log")):
            print(f"--- end of {p}\n" + "".join(open(p, errors="replace").readlines()[-15:]))
        raise SystemExit("INCOMPLETE: run the same cell again to continue, or send Hashir the text above.")
    print("COMPLETE. Send this zip back (EMPIRICAL_STUDY.md, step 5).")


if __name__ == "__main__":
    main()
