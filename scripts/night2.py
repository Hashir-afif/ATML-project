"""Night of 24-25 Dec: the reviewer's new stages, then the remaining old queue. Resumable and pausable.

Each run_fixes stage runs as two processes (--shard 0/2 and 1/2; measured: ~10.5 ms/step each vs 9.8 alone, so
roughly twice the throughput), then its --summary is saved to docs/results/fixes/<stage>_summary.txt.
Pause: pause_fixes.bat (creates PAUSE). Resume: run_night2.bat. Finished runs are always skipped.

    python -u scripts/night2.py
"""
import datetime
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, ROOT)
from tgp.system import keep_awake  # noqa: E402

PY = sys.executable
OUT = "docs/results/fixes"
FT_ORACLE = ["scripts/oracle_study.py", "--backbone", "resnet18", "--probe_holdout", "0.2", "--fix_sampling",
             "--denominator", "neg", "--lam", "0.25", "--seeds", "0", "--checkpoints", "250", "1000", "2500", "5000"]
PLAN = [  # reviewer's new stages first, then the old queue (user's choice for leftover time)
    ("stage", "lamsweep"), ("stage", "shortcut"), ("stage", "badpairs"),
    ("oracle", ["--targets", "sketch", "--out", "results/oracle_finetuned/sketch"]),
    ("stage", "corrupt"), ("stage", "original"),
    ("oracle", ["--targets", "art_painting", "cartoon", "photo", "--out", "results/oracle_finetuned/rest"]),
    ("stage", "core"),
]


def log(msg):
    line = f"[{datetime.datetime.now():%m-%d %H:%M:%S}] {msg}"
    print(line, flush=True)
    with open("night2.log", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def paused():
    return os.path.exists("PAUSE")


def run_stage(stage):
    procs = []
    for i in range(2):
        f = open(f"night2_{stage}_shard{i}.log", "a", encoding="utf-8")
        procs.append((subprocess.Popen([PY, "-u", "scripts/run_fixes.py", stage, "--shard", f"{i}/2"],
                                       stdout=f, stderr=subprocess.STDOUT), f))
    codes = [p.wait() for p, _ in procs]
    for _, f in procs:
        f.close()
    if paused():
        return False
    if any(c not in (0,) for c in codes):
        log(f"WARNING {stage}: exit codes {codes} (see night2_{stage}_shard*.log); continuing")
    with open(os.path.join(OUT, f"{stage}_summary.txt"), "w", encoding="utf-8") as f:
        subprocess.run([PY, "scripts/run_fixes.py", stage, "--summary"], stdout=f, stderr=subprocess.STDOUT)
    log(f"{stage}: done, summary -> {OUT}/{stage}_summary.txt")
    return True


def run_oracle(extra):
    out = extra[extra.index("--out") + 1]
    if os.path.exists(os.path.join(out, "summary.txt")):
        log(f"skip {out} (already finished)")
        return True
    with open("night2_ft_oracle.log", "a", encoding="utf-8") as f:
        code = subprocess.run([PY, "-u"] + FT_ORACLE + extra, stdout=f, stderr=subprocess.STDOUT).returncode
    log(f"fine-tuned oracle {out}: exit {code}")
    return not paused()


def main():
    if paused():
        os.remove("PAUSE")
    keep_awake()
    log("===== night2 started (or resumed)")
    for kind, arg in PLAN:
        if paused():
            break
        log(f"===== {kind} {arg if kind == 'stage' else arg[-1]}")
        ok = run_stage(arg) if kind == "stage" else run_oracle(arg)
        if not ok:
            break
    log("===== PAUSED (run run_night2.bat to resume)" if paused() else "===== night2 finished")


if __name__ == "__main__":
    main()
