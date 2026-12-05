"""Overnight pipeline: tune on source val -> final comparison -> results table. Fully resumable.

Stages (selection uses ONLY avg source-val accuracy over the 4 folds, seed 0; never target test):
  A  lambda for supcon, supcon_hard, pcl, tgp, l2rw                     results/hsweep/
  B  probe batch size for tgp and l2rw (0 = default)         results/hsweep/
  C  floor x clip for tgp and supcon_hard (the two weighted methods) results/hsweep/
  D  final: 7 methods x 4 held-out domains x seeds with the chosen settings; the TGP
     ablations (shuffled, samedomain) inherit TGP's chosen settings  results/final/
  E  summary table -> results/final/summary.txt, choices -> results/final/selected_configs.json

Re-running skips every run whose result.json exists, so after a crash / reboot just start it again.
A failed run is logged and skipped rather than stopping the night.

    python -u scripts/overnight.py              (or double-click run_overnight.bat)
"""
import argparse
import datetime
import json
import os
import subprocess
import sys
import traceback

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
from tgp.data import DOMAINS  # noqa: E402
from tgp.train import METHODS, get_args, run_dir, train  # noqa: E402

HDIR = os.path.join("results", "hsweep")
FDIR = os.path.join("results", "final")
DEFAULTS = {"lam": 0.5, "probe_size": 0, "floor": 0.2, "clip": 3.0}
ORDER = ["lam", "probe_size", "floor", "clip"]  # fixed order => stable tags, reuses earlier runs
FAILED = []


def log(msg):
    print(f"[{datetime.datetime.now():%H:%M:%S}] {msg}", flush=True)


def extra_args(cfg):
    """CLI args for non-default settings only (so tags match runs from scripts/hparam_sweep.py)."""
    out = []
    for k in ORDER:
        if k in cfg and float(cfg[k]) != float(DEFAULTS[k]):
            out += [f"--{k}", str(cfg[k])]
    return out


def tag_of(extra):
    return "_".join(f"{k.lstrip('-')}{v}" for k, v in zip(extra[::2], extra[1::2])).replace(".", "p")


def safe_train(argv):
    a = get_args(argv)
    if os.path.exists(os.path.join(run_dir(a), "result.json")):
        return
    try:
        train(a)
    except Exception:
        FAILED.append(" ".join(argv))
        log("RUN FAILED: " + " ".join(argv) + "\n" + traceback.format_exc())


def val_score(method, cfg, steps):
    """Run (if needed) one config on all 4 folds at seed 0; return avg source-val accuracy."""
    extra = extra_args(cfg)
    tag = tag_of(extra)
    vals = []
    for t in DOMAINS:
        argv = ["--method", method, "--target", t, "--seed", "0", "--out_dir", HDIR, "--steps", str(steps)] + \
               (["--tag", tag] if tag else []) + extra
        safe_train(argv)
        p = os.path.join(run_dir(get_args(argv)), "result.json")
        if os.path.exists(p):
            vals.append(json.load(open(p))["best_val"])
    score = 100 * sum(vals) / len(vals) if len(vals) == len(DOMAINS) else float("-inf")
    log(f"  {method:12s} {json.dumps(cfg):60s} avg source-val = {score:.2f}")
    return score


def pick(method, cfgs, steps):
    scored = [(val_score(method, c, steps), i, c) for i, c in enumerate(cfgs)]
    best = max(scored)[2]  # ties -> earlier (simpler / default-first) config
    log(f"  -> {method}: chose {best}")
    return best


def keep_awake():
    """Stop Windows from sleeping while this process runs (released automatically on exit)."""
    if os.name == "nt":
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)  # CONTINUOUS|SYSTEM_REQUIRED


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--out_root", default="results", help="change only for test runs")
    args = ap.parse_args()
    global HDIR, FDIR
    HDIR, FDIR = os.path.join(args.out_root, "hsweep"), os.path.join(args.out_root, "final")
    keep_awake()
    start = datetime.datetime.now()
    os.makedirs(FDIR, exist_ok=True)
    sel_path = os.path.join(FDIR, "selected_configs.json")

    log("Stage A: contrastive weight lambda")
    lams = [0.5, 0.25, 1.0, 2.0]  # default first so ties keep the default
    chosen = {"erm": {}}
    for m in ["supcon", "supcon_hard", "pcl", "tgp", "l2rw"]:
        chosen[m] = pick(m, [{"lam": l} for l in lams], args.steps)

    log("Stage B: probe batch size for TGP and L2RW (utility noise fix)")
    for m in ["tgp", "l2rw"]:
        chosen[m] = pick(m, [dict(chosen[m], probe_size=p) for p in [0, 128, 512]], args.steps)

    log("Stage C: floor x clip for the two weighted methods")
    grid = [(0.2, 3.0), (0.0, 3.0), (0.2, 5.0), (0.0, 5.0), (0.5, 3.0)]
    for m in ["tgp", "supcon_hard"]:
        chosen[m] = pick(m, [dict(chosen[m], floor=f, clip=c) for f, c in grid], args.steps)

    chosen["tgp_shuffled"] = dict(chosen["tgp"])
    chosen["tgp_samedomain"] = dict(chosen["tgp"])
    json.dump(chosen, open(sel_path, "w"), indent=1)
    log(f"selected configs -> {sel_path}\n" + json.dumps(chosen, indent=1))

    log(f"Stage D: final comparison, seeds {args.seeds}, {args.steps} steps")
    for seed in args.seeds:  # seed-major: if the night is cut short, completed seeds are full
        for t in DOMAINS:
            for m in METHODS:
                safe_train(["--method", m, "--target", t, "--seed", str(seed), "--out_dir", FDIR,
                            "--steps", str(args.steps)] + extra_args(chosen[m]))
        log(f"  seed {seed} done")

    log("Stage E: summary")
    out = subprocess.run([sys.executable, "scripts/aggregate.py", "--results", FDIR],
                         capture_output=True, text=True)
    summary = out.stdout + out.stderr
    with open(os.path.join(FDIR, "summary.txt"), "w") as f:
        f.write(f"selected configs (by source val): {json.dumps(chosen)}\n\n{summary}")
    print(summary, flush=True)
    log(f"ALL DONE in {datetime.datetime.now() - start}. failed runs: {len(FAILED)}")
    for f in FAILED:
        log("  failed: " + f)


if __name__ == "__main__":
    main()
