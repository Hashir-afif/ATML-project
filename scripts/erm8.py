"""Size-matched control for averaging predictions. Fixed on 26 December 2026, before any of these runs.

    python scripts/erm8.py train     20 fine-tuned ERM runs (PACS, 4 targets, seeds 3-7), the settings of the 'confirm' ERM runs, now with saved models
    python scripts/erm8.py average   evaluation only

Question: averaging the predictions of 8 methods gives 83.89, but the only ERM control had 3 models (83.31). Is it the methods or the number of models?
  8 ERM       averaged predictions of ERM with seeds 0-7
  8 methods   averaged predictions of the 8 methods with one seed, mean over seeds 0-2 (as before)
Main comparison: 8 methods - 8 ERM, final weights, 95% t-interval over the 4 targets. EMA weights are secondary.
  above 0: mixing methods helps beyond the number of models.   below 0: plain ERM is the better ensemble.   includes 0: no clear difference.
Limits, known in advance: seeds 0-2 were trained on Kaggle, seeds 3-7 on a laptop RTX 4060; only 4 targets, and one 8-model ERM average per target. The 8 methods share a
seed, so the same starting weights, while the 8 ERM models differ in theirs. This does NOT test averaging of weights (84.32): that needs ERM runs with the same start.
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import torch
from scipy import stats

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path[:0] = [ROOT, os.path.dirname(os.path.abspath(__file__))]
from average_models import name_of, predict  # noqa: E402
from tgp.data import DOMAINS  # noqa: E402
from tgp.images import ImageBank  # noqa: E402
from tgp.model import AdapterNet, ResNetBackbone  # noqa: E402
from tgp.system import keep_awake  # noqa: E402
from tgp.train import run_dir, train  # noqa: E402

OLD, OUT = "results/fixes/confirm/erm/erm", "results/erm8/erm"


def train_all(steps, only):
    keep_awake()
    todo = [(s, t) for s in range(3, 8) for t in DOMAINS][:only]
    for k, (s, t) in enumerate(todo, 1):
        with open(f"{OLD}/{t}/seed{s}/result.json") as f:
            c = argparse.Namespace(**json.load(f)["config"])
        assert (c.method, c.target, c.seed, c.finetune, c.steps) == ("erm", t, s, "all", 5000)
        c.out_dir, c.save_model, c.features, c.images = OUT if steps is None else OUT + "_smoke", True, "data/pacs_resnet18_feats.pt", None
        if steps:
            c.steps = c.eval_every = steps
        if os.path.exists(os.path.join(run_dir(c), "result.json")):
            continue
        t0 = time.time()
        print(f"[{k}/{len(todo)}]", end=" ", flush=True)
        train(c)
        print(f"   {time.time() - t0:.0f} s", flush=True)


def average(out):
    net = AdapterNet(backbone=ResNetBackbone("resnet18")).to("cuda")
    paths = {}
    for p in sorted(glob.glob("results/fixes_models/**/model.pt", recursive=True)) + sorted(glob.glob(f"{out}/**/model.pt", recursive=True)):
        c = torch.load(p, map_location="cpu")["config"]
        paths.setdefault((c["target"], c["seed"], "erm" if c["method"] == "erm" else name_of(c)), p)
    methods = sorted({k[2] for k in paths})
    print(f"{len(paths)} models; methods {methods}; ERM seeds {sorted({k[1] for k in paths if k[2] == 'erm'})}")
    rows = {w: {} for w in ("model", "ema")}
    for t in DOMAINS:
        bank = ImageBank("data/pacs_images.pt", t, "cuda")
        y = bank.labels[bank.test_idx]

        def acc(p):
            return 100 * (p.argmax(1) == y).float().mean().item()
        for w in rows:
            pr = {k[1:]: predict(net, torch.load(p, map_location="cpu")[w], lambda: (x for x, _ in bank.eval_batches("test")), True) for k, p in paths.items() if k[0] == t}
            erm = [pr[(s, "erm")] for s in range(8) if (s, "erm") in pr]
            r = {"single ERM": np.mean([acc(p) for p in erm]), "probs: ERM, 3 seeds (0-2)": acc(sum(erm[:3])), f"probs: ERM, {len(erm)} seeds": acc(sum(erm)),
                 "probs: 8 methods, 1 seed": np.mean([acc(sum(pr[(s, m)] for m in methods)) for s in range(3)])}
            for k, v in r.items():
                rows[w].setdefault(k, []).append(v)
            if w == "model":
                for s in range(3, 8):
                    if (s, "erm") in pr:
                        with open(f"{OLD}/{t}/seed{s}/result.json") as f:
                            print(f"  check {t} seed {s}: laptop {acc(pr[(s, 'erm')]):.2f}, Kaggle {100 * json.load(f)['final_test']:.2f}")
        del bank
        print(f"done {t}", flush=True)
    for w, title in (("model", "final weights (main)"), ("ema", "EMA weights (secondary)")):
        print(f"\nTarget accuracy, {title}\n{'':<32}" + "".join(f"{t[:7]:>9}" for t in DOMAINS) + f"{'avg':>8}")
        for k, v in rows[w].items():
            print(f"{k:<32}" + "".join(f"{x:>9.2f}" for x in v) + f"{np.mean(v):>8.2f}")
        a, b = [np.array(v) for k, v in rows[w].items() if k.startswith("probs")][:0:-1]
        d = a - b
        h = stats.t.ppf(0.975, 3) * d.std(ddof=1) / 2
        print(f"8 methods - 8 ERM: {d.mean():+.2f} [{d.mean() - h:+.2f}, {d.mean() + h:+.2f}] over 4 targets")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["train", "average"])
    ap.add_argument("--steps", type=int, default=None, help="only for smoke tests (writes to another folder)")
    ap.add_argument("--only", type=int, default=20, help="only for smoke tests: the first runs")
    a = ap.parse_args()
    torch.Tensor.pin_memory = lambda self, *x, **k: self  # speed option only; the pinned copy of the images may not fit in the laptop's memory
    os.chdir(ROOT)
    train_all(a.steps, a.only) if a.what == "train" else average(OUT if a.steps is None else OUT + "_smoke")
