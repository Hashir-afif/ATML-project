"""Night of 25 December: wait for ft_oracle, then use the GPU for one job at a time. Every step can be resumed.

    run_headroom_night.bat        (or: python -u -m headroom.night)       log: headroom_night.log
1. ft_oracle (waits; restarts it only if it stopped early and was not paused)   1b. the 'dial' stage (220 short runs, two at a
time)   1c. weight pairs or examples, PACS (worktree ../ATML-weights, 160 runs)   2. judge labels SHP   3. SHP with tuned learning rates, then alignment and
reach there   4. judge labels PACS (the first to drop if time is short)   5. averaging of the 96 fine-tuned models   6. HH-RLHF features   7. HH-RLHF,
first protocol   8. HH-RLHF, tuned learning rates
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


def elsewhere(name, folder, script, run, summary, out, total, table):
    """Two processes at once with the code of another worktree; results and the summary table stay in this folder."""
    code = os.path.join(os.path.dirname(ROOT), folder)
    log(f"start {name}")
    t = time.time()
    procs = []
    for i in range(2):
        f = open(f"{folder.lower()}_shard{i}.log", "a", encoding="utf-8")
        procs.append(subprocess.Popen([sys.executable, "-u", script, *run, "--shard", f"{i}/2"], cwd=code, stdout=f, stderr=subprocess.STDOUT))
    codes = [p.wait() for p in procs]
    n = len(glob.glob(os.path.join(out, "**", "result.json"), recursive=True))
    log(f"{'done' if n == total else 'FAILED'} {name}: {n}/{total} runs, exit codes {codes}, {(time.time() - t) / 60:.1f} min")
    with open(table, "w", encoding="utf-8") as f:
        subprocess.run([sys.executable, script, *summary], cwd=code, stdout=f, stderr=subprocess.STDOUT, env=dict(os.environ, PYTHONUTF8="1"))


FEATS = os.path.join(ROOT, "data", "pacs_resnet18_feats.pt")


def weight_on():
    """Does a perfect judge help more when it weights examples than when it weights pairs? Plan: WEIGHT_ON.md in ../ATML-weights."""
    base = os.path.join(ROOT, "results", "weight_on")
    args = ["--dataset", "pacs", "--base", base]
    elsewhere("weight-on PACS", "ATML-weights", "scripts/run_weight_on.py", ["run", *args, "--features", FEATS], ["summary", *args],
              os.path.join(base, "pacs"), 160, f"{FIX}/weight_on_pacs_summary.txt")


def judge_labels_pacs():
    """Does TGP learn its judge's labels? Code in ../ATML-judge, branch judge-labels."""
    out = os.path.join(ROOT, "results", "judge_labels")
    args = ["--base", out, "--features", FEATS]
    elsewhere("judge labels PACS", "ATML-judge", "scripts/run_judge_labels.py", args, [*args, "--summary"], out, 140, f"{FIX}/judge_labels_summary.txt")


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
    weight_on()
    step("judge labels SHP", ["-m", "headroom.judge_labels", "shp"], to="judge_shp.log")
    tuned = {"HEADROOM_OUT": os.path.join(ROOT, "headroom", "results_tuned")}
    if step("SHP tuned", ["-m", "headroom.tuned", "shp"]):
        step("SHP tuned report", ["-m", "headroom.report", "shp"], env=tuned)
        step("SHP alignment", ["-m", "headroom.alignment", "shp"], to="alignment_shp.log")
    judge_labels_pacs()
    step("model averaging", ["scripts/average_models.py", "--models", "results/fixes_models"], to=f"{FIX}/average_models.txt", done=f"{FIX}/average_models.txt")
    if step("HH features", ["-m", "headroom.features", "hh"], done="headroom/cache/hh_features.pt") and \
            step("HH assemble", ["-m", "headroom.features", "hh", "--assemble"], done="headroom/cache/hh_features.pt"):
        if step("HH first protocol", ["-m", "headroom.experiments", "hh"]):
            step("HH report", ["-m", "headroom.report", "hh"])
        if step("HH tuned", ["-m", "headroom.tuned", "hh"]):
            step("HH tuned report", ["-m", "headroom.report", "hh"], env=tuned)
    log("===== night queue finished")


if __name__ == "__main__":
    main()
