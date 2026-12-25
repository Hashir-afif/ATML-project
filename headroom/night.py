"""Night of 25 December: wait for ft_oracle, then use the GPU for one job at a time. Every step can be resumed.

    run_headroom_night.bat        (or: python -u -m headroom.night)       log: headroom_night.log
1. ft_oracle (waits; restarts it only if it stopped early and was not paused)   1b. the 'dial' stage (220 short runs, two at a
time)   1c. judge labels, PACS and SHP   2. averaging of the 96 fine-tuned models   3. SHP with tuned learning rates   4. HH-RLHF features   5. HH-RLHF, first protocol   6. HH-RLHF, tuned learning rates
"""
import datetime
import glob
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, ROOT)
from tgp.system import keep_awake  # noqa: E402

FIX = "docs/results/fixes"


def log(msg):
    line = f"[{datetime.datetime.now():%m-%d %H:%M:%S}] {msg}"
    print(line, flush=True)
    with open("headroom_night.log", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def oracle_running():
    out = subprocess.run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Process -Filter \"name='python.exe'\").CommandLine"],
                         capture_output=True, text=True).stdout
    return "run_fixes.py ft_oracle" in out.replace("  ", " ")


def step(name, args, to="headroom_night_output.log", env=None, done=None):
    if done and os.path.exists(done):
        log(f"skip {name}: {done} exists")
        return True
    log(f"start {name}")
    t = time.time()
    tmp = to + ".tmp" if done == to else to
    with open(tmp, "w" if done == to else "a", encoding="utf-8") as f:
        code = subprocess.run([sys.executable, "-u", *args], stdout=f, stderr=subprocess.STDOUT,
                              env=dict(os.environ, PYTHONUTF8="1", TOKENIZERS_PARALLELISM="false", **(env or {}))).returncode
    if code == 0 and done == to:
        os.replace(tmp, to)
    log(f"{'done' if code == 0 else 'FAILED (exit ' + str(code) + ')'} {name}, {(time.time() - t) / 60:.1f} min")
    return code == 0


def dial():
    """Two processes at once: measured on 24 December at nearly twice the speed of one."""
    log("start dial")
    t = time.time()
    procs = []
    for i in range(2):
        f = open(f"dial_shard{i}.log", "a", encoding="utf-8")
        procs.append(subprocess.Popen([sys.executable, "-u", "scripts/run_fixes.py", "dial", "--shard", f"{i}/2"], stdout=f, stderr=subprocess.STDOUT))
    codes = [p.wait() for p in procs]
    n = len(glob.glob("results/fixes/dial/**/result.json", recursive=True))
    log(f"{'done' if n == 220 else 'FAILED'} dial: {n}/220 runs, exit codes {codes}, {(time.time() - t) / 60:.1f} min")
    step("dial summary", ["scripts/run_fixes.py", "dial", "--summary"], to=f"{FIX}/dial_summary.txt")


def judge_labels():
    """Does TGP learn its judge's labels? PACS (code in the worktree ../ATML-judge, branch judge-labels, two processes), then SHP."""
    code, out = os.path.join(os.path.dirname(ROOT), "ATML-judge"), os.path.join(ROOT, "results", "judge_labels")
    args = ["scripts/run_judge_labels.py", "--base", out, "--features", os.path.join(ROOT, "data", "pacs_resnet18_feats.pt")]
    log("start judge labels PACS")
    t = time.time()
    procs = []
    for i in range(2):
        f = open(f"judge_shard{i}.log", "a", encoding="utf-8")
        procs.append(subprocess.Popen([sys.executable, "-u", *args, "--shard", f"{i}/2"], cwd=code, stdout=f, stderr=subprocess.STDOUT))
    codes = [p.wait() for p in procs]
    n = len(glob.glob(os.path.join(out, "**", "result.json"), recursive=True))
    log(f"{'done' if n == 140 else 'FAILED'} judge labels PACS: {n}/140 runs, exit codes {codes}, {(time.time() - t) / 60:.1f} min")
    with open(f"{FIX}/judge_labels_summary.txt", "w", encoding="utf-8") as f:
        subprocess.run([sys.executable, *args, "--summary"], cwd=code, stdout=f, stderr=subprocess.STDOUT, env=dict(os.environ, PYTHONUTF8="1"))
    step("judge labels SHP", ["-m", "headroom.judge_labels", "shp"], to="judge_shp.log")


def main():
    keep_awake()
    log("===== night queue started")
    while oracle_running():
        time.sleep(60)
    time.sleep(20)
    n = len(glob.glob("results/fixes/ft_oracle/**/result.json", recursive=True))
    log(f"ft_oracle is not running any more: {n}/24 runs")
    if n < 24 and not os.path.exists("PAUSE"):
        step("rest of ft_oracle", ["scripts/run_fixes.py", "ft_oracle"], to="ft_oracle.log")
    step("ft_oracle summary", ["scripts/run_fixes.py", "ft_oracle", "--summary"], to=f"{FIX}/ft_oracle_summary.txt", done=f"{FIX}/ft_oracle_summary.txt")
    dial()
    judge_labels()
    step("model averaging", ["scripts/average_models.py", "--models", "results/fixes_models"], to=f"{FIX}/average_models.txt", done=f"{FIX}/average_models.txt")
    tuned = {"HEADROOM_OUT": os.path.join(ROOT, "headroom", "results_tuned")}
    if step("SHP tuned", ["-m", "headroom.tuned", "shp"]):
        step("SHP tuned report", ["-m", "headroom.report", "shp"], env=tuned)
    if step("HH features", ["-m", "headroom.features", "hh"], done="headroom/cache/hh_features.pt") and \
            step("HH assemble", ["-m", "headroom.features", "hh", "--assemble"], done="headroom/cache/hh_features.pt"):
        if step("HH first protocol", ["-m", "headroom.experiments", "hh"]):
            step("HH report", ["-m", "headroom.report", "hh"])
        if step("HH tuned", ["-m", "headroom.tuned", "hh"]):
            step("HH tuned report", ["-m", "headroom.report", "hh"], env=tuned)
    log("===== night queue finished")


if __name__ == "__main__":
    main()
