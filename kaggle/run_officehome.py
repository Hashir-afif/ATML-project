"""Run the whole Office-Home experiment on Kaggle (T4 x2):  python kaggle/run_officehome.py

One account does all 280 runs, because they must share one feature file. In order: images, features, tests, 40 ERM runs, the safety
check (stops here if class-balanced batches hurt ERM, unless --after_check), 240 pair runs, tables. Writes officehome_frozen.zip and keeps the feature file.
Finished steps and runs are skipped, so in an open session the same command continues.
"""
import argparse
import glob
import os
import subprocess
import sys
import time
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def sh(*cmd, check=True):
    print("\n$ python " + " ".join(cmd), flush=True)
    return subprocess.run([sys.executable, "-u", *cmd], cwd=ROOT, check=check).returncode


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/kaggle/working" if os.path.isdir("/kaggle/working") else ROOT)
    ap.add_argument("--per_gpu", type=int, default=2, help="processes per GPU; these runs are small, so two fit easily")
    ap.add_argument("--max_hours", type=float, default=8, help="start no new runs after this, so that the results are always saved")
    ap.add_argument("--after_check", action="store_true", help="go on although the safety check failed (decided on 25 December, see OFFICE_HOME.md)")
    ap.add_argument("--followup", action="store_true", help="only the 120 follow-up runs (OFFICE_HOME.md); writes officehome_followup.zip")
    ap.add_argument("--weight_on", action="store_true", help="only the 160 Office-Home runs of WEIGHT_ON.md; writes weight_on_officehome.zip")
    ap.add_argument("--extra", nargs=argparse.REMAINDER, default=[], help="TEST ONLY: extra flags for tgp.train (put last)")
    a = ap.parse_args()
    start = time.time()
    import torch
    gpus = torch.cuda.device_count()
    if not gpus:
        raise SystemExit("No GPU. In the notebook: Settings -> Accelerator -> GPU T4 x2, then run again.")
    print(f"{gpus} x {torch.cuda.get_device_name(0)}, torch {torch.__version__}", flush=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements.txt"], cwd=ROOT, check=True)
    feats = os.path.join(a.out, "officehome_resnet18_feats.pt")
    if not os.path.exists(feats):
        if not os.path.exists(os.path.join(ROOT, "data", "officehome_images.pt")):
            sh("scripts/prepare_images.py", "--dataset", "officehome")
        sh("scripts/prepare_officehome_feats.py", "--out", feats)
    sh("-m", "pytest", "tests", "-q", "-p", "no:warnings")
    name, total = ("weight_on_officehome", 160) if a.weight_on else ("officehome_followup", 120) if a.followup else ("officehome_frozen", 280)
    res = os.path.join(a.out, name)
    pause = os.path.join(ROOT, "PAUSE")

    def count():
        return len(glob.glob(os.path.join(res, "**", "result.json"), recursive=True))

    def phase(part, total):
        n, t, before, procs = gpus * a.per_gpu, time.time(), count(), []
        for k in range(n):
            log = open(os.path.join(a.out, f"officehome_{part}_{k}.log"), "a")
            cmd = [sys.executable, "-u", "scripts/run_officehome.py", "run", "--part", part, "--out", res, "--shard", f"{k}/{n}",
                   "--extra", "--features", feats, *a.extra]
            if part == "weight_on":
                cmd = [sys.executable, "-u", "scripts/run_weight_on.py", "run", "--dataset", "officehome", "--base", res, "--shard", f"{k}/{n}",
                       "--features", feats, *a.extra]
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(k % gpus), OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
            procs.append(subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT))
        print(f"\n{part}: {total} runs in {n} processes", flush=True)
        shown = 0
        while any(p.poll() is None for p in procs):
            time.sleep(5)
            if time.time() - start > a.max_hours * 3600 and not os.path.exists(pause):
                print("time limit: finishing the current runs only", flush=True)
                open(pause, "w").close()
            done, spent = count() - before, (time.time() - t) / 60
            if done and time.time() - shown > 300:
                print(f"{done}/{total} runs, {spent:.0f} min so far, about {spent / done * (total - done):.0f} min left", flush=True)
                shown = time.time()
        codes = [p.returncode for p in procs]
        print(f"{part}: {count() - before} runs in {(time.time() - t) / 60:.0f} min, exit codes {codes}", flush=True)
        for k, c in enumerate(codes):
            if c:
                print(f"--- end of officehome_{part}_{k}.log\n" + "".join(open(os.path.join(a.out, f"officehome_{part}_{k}.log"), errors="replace").readlines()[-15:]))
        return not any(codes)

    single = a.followup or a.weight_on
    ok = phase("weight_on" if a.weight_on else "followup", total) if single else phase("erm", 40)
    if ok and not single and sh("scripts/run_officehome.py", "check", "--out", res, check=False) != 0:
        ok = a.after_check
        print("continuing anyway: --after_check" if ok else "stopped by the safety check", flush=True)
    ok = ok and (single or phase("pairs", 240))
    if a.weight_on:
        sh("scripts/run_weight_on.py", "summary", "--dataset", "officehome", "--base", res, check=False)
    else:
        sh("scripts/run_officehome.py", "followup" if a.followup else "summary", "--out", res, check=False)
    path = os.path.join(a.out, f"{name}.zip")
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for p in glob.glob(os.path.join(res, "**", "*"), recursive=True):
            if os.path.isfile(p):
                z.write(p, f"results/{name}/" + os.path.relpath(p, res).replace(os.sep, "/"))
    print(f"\n{count()} of {total} runs finished\nwrote {path}")
    if not ok or count() != total:
        raise SystemExit("INCOMPLETE: send Hashir this log and the zip.")
    print(f"COMPLETE. Send {name}.zip back.")


if __name__ == "__main__":
    main()
