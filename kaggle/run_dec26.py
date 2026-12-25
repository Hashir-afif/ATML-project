"""Run one job of 26 December on Kaggle:  python kaggle/run_dec26.py --job A      (the notebooks do this; plan: DEC26.md)

One process per GPU. Every finished run is saved at once, finished runs are skipped, and no run starts that would end less than 30 minutes before
the session limit. To continue in a new session, attach the output of the earlier one as input. Writes results_<job>.zip (no model weights).
"""
import argparse
import glob
import os
import shutil
import subprocess
import sys
import time
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOTAL = {"A": 240, "B": 200, "C": 30}
NEEDS = {"A": ["pacs_resnet18_feats.pt"], "B": ["pacs_resnet18_feats.pt", "officehome_resnet18_feats.pt"], "C": ["shp14.pt"]}


def is_result(job, rel):
    """Path below <job>/ of a finished run."""
    p = rel.replace("\\", "/")
    return p.endswith("/result.json") if job != "C" else p.startswith("seed") and p.endswith(".json") and "/" not in p


def restore(job, inputs, base):
    """Copy finished runs from any earlier output (folder or zip) that is attached as input."""
    n = 0
    for z in glob.glob(os.path.join(inputs, "**", f"results_{job}*.zip"), recursive=True):
        with zipfile.ZipFile(z) as f:
            for name in f.namelist():
                rel = name.split(f"{job}/", 1)[-1]
                dst = os.path.normpath(os.path.join(base, job, rel))
                if name.startswith(f"{job}/") and dst.startswith(os.path.normpath(base)) and not name.endswith("/") and not os.path.exists(dst):
                    os.makedirs(os.path.dirname(dst), exist_ok=True)
                    with f.open(name) as a, open(dst, "wb") as b:
                        shutil.copyfileobj(a, b)
                    n += is_result(job, rel)
    for d in glob.glob(os.path.join(inputs, "**", "dec26", job), recursive=True) + glob.glob(os.path.join(inputs, "**", f"results_{job}*", job), recursive=True):
        for p in glob.glob(os.path.join(d, "**", "*"), recursive=True):
            rel = os.path.relpath(p, d)
            dst = os.path.join(base, job, rel)
            if os.path.isfile(p) and not p.endswith(".tmp") and not os.path.exists(dst):
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                shutil.copy(p, dst)
                n += is_result(job, rel)
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", choices=list(TOTAL), required=True)
    ap.add_argument("--features_dir", required=True)
    ap.add_argument("--inputs", default="/kaggle/input")
    ap.add_argument("--out", default="/kaggle/working")
    ap.add_argument("--session_hours", type=float, default=12, help="Kaggle's limit for a GPU session")
    ap.add_argument("--extra", nargs=argparse.REMAINDER, default=[], help="TEST ONLY: extra flags for the runs (put last)")
    a = ap.parse_args()
    start = time.time()
    job, base, total = a.job, os.path.join(a.out, "dec26"), TOTAL[a.job]
    os.makedirs(os.path.join(base, job), exist_ok=True)
    import torch
    gpus = torch.cuda.device_count()
    if not gpus:
        raise SystemExit("\nSTOP: no GPU. In the notebook: Settings -> Accelerator -> GPU T4 x2. Then press 'Save & Run All' again.")
    kinds = {torch.cuda.get_device_name(i) for i in range(gpus)}
    print(f"JOB {job}: {gpus} x {', '.join(kinds)}, torch {torch.__version__}", flush=True)
    for i in range(gpus):  # some new torch versions no longer support Kaggle's P100
        try:
            assert (torch.ones(8, device=f"cuda:{i}") + 1).sum().item() == 16
        except Exception as e:
            raise SystemExit(f"\nSTOP: this GPU does not work with this notebook ({e}).\nSettings -> Accelerator -> GPU T4 x2, then 'Save & Run All' again.")
    missing = [f for f in NEEDS[job] if not os.path.exists(os.path.join(a.features_dir, f))]
    if missing:
        raise SystemExit(f"\nSTOP: {', '.join(missing)} not found. Add the dataset to this notebook (Add Input), then run again.")

    def count():
        top = os.path.join(base, job)
        return sum(is_result(job, os.path.relpath(p, top)) for p in glob.glob(os.path.join(top, "**", "*.json"), recursive=True))
    print(f"runs taken over from an earlier session: {restore(job, a.inputs, base)}", flush=True)
    stop_at, before, procs, logs = start + (a.session_hours - 0.5) * 3600, count(), [], []
    for k in range(gpus):
        logs.append(os.path.join(a.out, f"job{job}_gpu{k}.log"))
        cmd = [sys.executable, "-u", "-m", "headroom.more_judges", "run", "--data", os.path.join(a.features_dir, "shp14.pt"), "--out", os.path.join(base, "C")] if job == "C" else [
            sys.executable, "-u", "scripts/run_dec26.py", "run", "--job", job, "--base", base, "--features_dir", a.features_dir]
        cmd += ["--shard", f"{k}/{gpus}", "--stop_at", str(stop_at), *a.extra]
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(k), OMP_NUM_THREADS="2", PYTHONUTF8="1")
        procs.append(subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=open(logs[-1], "a"), stderr=subprocess.STDOUT))
    print(f"{total - before} of {total} {'parts' if job == 'C' else 'runs'} to do, one process per GPU", flush=True)
    t, shown = time.time(), 0
    while any(p.poll() is None for p in procs):
        time.sleep(2)
        done = count() - before
        if done >= min(6 if job != "C" else 2, total - before) and time.time() - shown > (300 if shown else 0):
            spent = (time.time() - t) / 60
            all_ = spent / done * (total - before)
            print(f"{before + done}/{total} finished after {spent:.1f} min. Expected total about {all_:.0f} min ({all_ / 60:.1f} h), about {all_ - spent:.0f} min left", flush=True)
            shown = time.time()
    codes = [p.returncode for p in procs]
    print(f"finished in {(time.time() - t) / 60:.0f} min, exit codes {codes}", flush=True)
    for c, log in zip(codes, logs):
        if c:
            print(f"--- end of {log}\n" + "".join(open(log, errors="replace").readlines()[-20:]), flush=True)
    text = subprocess.run([sys.executable, *(["-m", "headroom.more_judges", "summary", "--out", os.path.join(base, "C")] if job == "C" else
                                             ["scripts/run_dec26.py", "summary", "--job", job, "--base", base])], cwd=ROOT, capture_output=True, text=True, encoding="utf-8",
                          env=dict(os.environ, PYTHONUTF8="1"))
    tables = text.stdout + (text.stderr if text.returncode else "")
    print("\n" + tables, flush=True)
    with open(os.path.join(a.out, f"summary_{job}.txt"), "w", encoding="utf-8") as f:
        f.write(tables)
    path = os.path.join(a.out, f"results_{job}.zip")
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for p in glob.glob(os.path.join(base, job, "**", "*"), recursive=True):
            if os.path.isfile(p) and not p.endswith((".tmp", ".pt")):
                z.write(p, f"{job}/" + os.path.relpath(p, os.path.join(base, job)).replace(os.sep, "/"))
        for p in [*logs, os.path.join(a.out, f"summary_{job}.txt")]:
            z.write(p, os.path.basename(p))
    print(f"wrote {path} ({os.path.getsize(path) / 1e6:.1f} MB)")
    if count() == total and not any(codes) and text.returncode == 0:
        print(f"\n########  COMPLETE: {total} of {total}. Send results_{job}.zip back.  ########")
    else:
        print(f"\n########  NOT COMPLETE: {count()} of {total}. Send results_{job}.zip back anyway, and see 'If it stops' in KAGGLE_RUN_ME.md.  ########")


if __name__ == "__main__":
    main()
