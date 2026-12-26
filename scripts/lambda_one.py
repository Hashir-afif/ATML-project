"""Run lists, archive checks and paired analysis for LAMBDA_ONE.md."""
import argparse
from io import BytesIO
import json
import math
from pathlib import Path
import re
import sys
from zipfile import ZipFile

import numpy as np
from scipy.stats import t

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import run_fixes
from tgp.data import DOMAINS
from tgp.train import get_args, run_dir

RESULTS = ROOT / "docs/results/fixes"
SHARDS = 5
METHODS = ("tgp", "tgp_shuffled")
BASE = "results/fixes"
# The only difference between these two revisions is the status table in LAMBDA_ONE.md.
STUDY_COMMITS = {
    "73d16e8564a011d1bac46298d5791942685cc9dc",
    "3fd381b2d6cee620712cf93ffd65d0e155238285",
}


def check_provenance(manifests):
    commits = {m["commit"] for m in manifests}
    environments = {(m["torch"], m["cuda"], m["images_sha256"]) for m in manifests}
    if len(environments) != 1 or (len(commits) != 1 and commits != STUDY_COMMITS):
        raise ValueError("Inconsistent code, environment or image cache")


def jobs(shard, gpu=None):
    """Keep each matched comparison together and rotate the two GPU assignments."""
    if shard not in range(SHARDS) or gpu not in (None, 0, 1):
        raise ValueError("Invalid shard or GPU")
    # Use the actual confirmation template, including the corrected sampling and loss.
    templates = [get_args(argv) for argv in run_fixes.build("confirm", BASE)]
    for index in range(shard, 8 * len(DOMAINS), SHARDS):
        seed, domain = divmod(index, len(DOMAINS))
        for slot, method in enumerate(METHODS):
            if gpu is not None and gpu != (slot + index // SHARDS) % 2:
                continue
            args = next(a for a in templates if a.method == method and a.target == DOMAINS[domain])
            yield argparse.Namespace(**{**vars(args), "seed": seed, "lam": 1.0,
                                        "out_dir": f"{BASE}/lambda_one/{method}"})


def key(args):
    return args.method, args.target, args.seed


def verify(raw, args, *, historical=False):
    result = json.loads(raw)
    config = result["config"]
    if historical and args.seed < 3:
        config.setdefault("log_oracle_rho", False)
        config.setdefault("shortcut", 1.0)
    for field, value in vars(args).items():
        if field not in ("out_dir", "device") and (field not in config or config[field] != value):
            raise ValueError(f"{key(args)}: unexpected {field}")
    if config["device"] != "cuda":
        raise ValueError("Expected CUDA training")
    history = result["history"]
    if [h["step"] for h in history] != list(range(args.eval_every, args.steps + 1, args.eval_every)):
        raise ValueError("Incomplete history")
    for h in history:
        if any(not 0 <= h[k] <= 1 for k in ("val", "test", "val_ema", "test_ema")):
            raise ValueError("Invalid accuracy")
        if not all(math.isfinite(h[k]) for k in ("loss_cls", "loss_con")):
            raise ValueError("Non-finite loss")
    for suffix in ("", "_ema"):
        best = max(history, key=lambda h: h["val" + suffix])
        for name, row, field in (("best_step", best, "step"), ("best_val", best, "val" + suffix),
                                 ("test_at_best_val", best, "test" + suffix),
                                 ("final_val", history[-1], "val" + suffix),
                                 ("final_test", history[-1], "test" + suffix)):
            if result[name + suffix] != row[field]:
                raise ValueError(f"Inconsistent {name}{suffix}")
    for field in ("ms_per_step", "ms_scoring_per_scored_step"):
        if not math.isfinite(result[field]) or result[field] < 0:
            raise ValueError(f"Invalid {field}")
    return result


def verify_diag(raw, result):
    n = result["diag_summary"]["n_pairs"]
    with np.load(BytesIO(raw), allow_pickle=False) as data:
        arrays = {k: data[k] for k in ("step", "cls", "sim", "util", "weight", "bad")}
    if n <= 0 or any(a.shape != (n,) or not np.isfinite(a).all() for a in arrays.values()):
        raise ValueError("Invalid diagnostic arrays")
    steps, counts = np.unique(arrays["step"], return_counts=True)
    config = result["config"]
    if (not np.array_equal(steps, np.arange(0, config["steps"], config["diag_every"]))
            or max(counts) > config["max_pairs"] or arrays["bad"].any() or (arrays["weight"] < 0).any()):
        raise ValueError("Unexpected diagnostic steps, pairs or weights")


def baselines(folder=RESULTS):
    records = {}
    for stage, prefix in (("finetune", "fixes_finetune"), ("confirm", "confirm")):
        expected = {}
        for argv in run_fixes.build(stage, BASE):
            args = get_args(argv)
            if args.method in (*METHODS, "erm") and not args.gate:
                expected[run_dir(args) + "/result.json"] = args
        for shard in range(SHARDS):
            with ZipFile(folder / f"{prefix}_shard_{shard}.zip") as archive:
                for member in archive.infolist():
                    if member.filename in expected:
                        args = expected[member.filename]
                        if key(args) in records:
                            raise ValueError(f"Duplicate baseline {key(args)}")
                        records[key(args)] = verify(archive.read(member), args, historical=True)
    if len(records) != 96:
        raise ValueError(f"Found {len(records)}/96 baselines")
    return records


def read_shard(path, shard):
    records = {}
    with ZipFile(path) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        if (not re.fullmatch("[a-f0-9]{40}", manifest["commit"])
                or not re.fullmatch("[a-f0-9]{64}", manifest["images_sha256"])
                or not manifest["torch"] or not manifest["cuda"]):
            raise ValueError("Incomplete source, image or environment metadata")
        planned = list(jobs(shard))
        if manifest["shard"] != shard or manifest["runs"] != [list(key(a)) for a in planned]:
            raise ValueError("Unexpected shard or run list")
        if len(manifest["devices"]) != 2 or any("T4" not in d for d in manifest["devices"]):
            raise ValueError("Expected two T4 GPUs")
        names = {"manifest.json"}
        for args in planned:
            directory = run_dir(args)
            raw, diag = directory + "/result.json", directory + "/diag.npz"
            names.update((raw, diag))
            result = verify(archive.read(raw), args)
            verify_diag(archive.read(diag), result)
            records[key(args)] = result
        if sorted(names) != sorted(archive.namelist()):
            raise ValueError("Duplicate or unexpected ZIP members")
    return manifest, records


def accuracy(records, method):
    return np.array([[100 * records[method, domain, seed]["test_at_best_val"]
                      for domain in DOMAINS] for seed in range(8)])


def interval(values):
    mean = values.mean()
    half = t.ppf(.975, len(values) - 1) * values.std(ddof=1) / np.sqrt(len(values))
    return f"{mean:+.2f} [{mean-half:+.2f}, {mean+half:+.2f}]"


def summary(old, new):
    erm = accuracy(old, "erm")
    weak, weak_shuffle = (accuracy(old, name) for name in METHODS)
    strong, shuffle = (accuracy(new, name) for name in METHODS)
    primary = strong - shuffle
    contrasts = {"Primary TGP - shuffled at 1": primary, "TGP at 1 - ERM": strong - erm,
                 "TGP 1 - 0.1": strong - weak, "Shuffled 1 - 0.1": shuffle - weak_shuffle,
                 "Interaction": primary - (weak - weak_shuffle)}
    lines = ["PACS full fine-tuning | source-selected target accuracy (%)",
             "Primary comparison first. Other intervals are exploratory. Historical environments may differ."]
    for seeds in (slice(0, 8), slice(0, 3), slice(3, 8)):
        lines.append(f"\nSeeds {seeds.start}-{seeds.stop-1}     " + "  ".join(DOMAINS) + "  mean")
        for name, values in (("ERM", erm), ("TGP 0.1", weak), ("Shuffled 0.1", weak_shuffle),
                             ("TGP 1", strong), ("Shuffled 1", shuffle)):
            lines.append(f"{name:16}" + "".join(f"{v:10.2f}" for v in values[seeds].mean(0))
                         + f"{values[seeds].mean():9.2f}")
        lines.append("Paired differences in percentage points with 95% t intervals over seeds")
        for name, values in contrasts.items():
            lines.append(f"{name:31} {interval(values[seeds].mean(1))}")
    lines.append("\nPrimary difference per seed (0-7): " + " ".join(f"{v:+.2f}" for v in primary.mean(1)))
    lines.append("Mean timing (ms/step, scoring ms) and checkpoint losses (CE, contrastive)")
    for method in METHODS:
        rows = [r for (m, _, _), r in new.items() if m == method]
        times = [np.mean([r[k] for r in rows]) for k in ("ms_per_step", "ms_scoring_per_scored_step")]
        losses = [np.mean([h[k] for r in rows for h in r["history"]]) for k in ("loss_cls", "loss_con")]
        lines.append(method + "  " + "  ".join(f"{v:.4f}" for v in times + losses))
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry", action="store_true")
    parser.add_argument("--folder", type=Path, default=RESULTS)
    options = parser.parse_args()
    old = baselines()
    print("Verified 96 historical runs")
    for method in ("erm", *METHODS):
        values = accuracy(old, method)
        print(f"{method} seeds 0-2: {values[:3].mean():.2f}, seeds 3-7: {values[3:].mean():.2f}")
    if options.dry:
        assignments = [key(a) for shard in range(SHARDS) for gpu in range(2) for a in jobs(shard, gpu)]
        expected = {k for k in old if k[0] in METHODS}
        if len(assignments) != 64 or set(assignments) != expected:
            raise ValueError("New jobs do not match the historical seed-target grid")
    new = {}
    manifests = []
    for shard in range(SHARDS):
        if options.dry:
            print(f"Shard {shard}: {len(list(jobs(shard)))} runs")
            for gpu in range(2):
                print("GPU", gpu, [key(a) for a in jobs(shard, gpu)])
            continue
        path = options.folder / f"lambda_one_shard_{shard}.zip"
        if not path.exists():
            print(f"Missing {path.name}")
            continue
        manifest, records = read_shard(path, shard)
        manifests.append(manifest)
        new.update(records)
        print(f"Verified {path.name}: {len(records)} runs")
    if options.dry:
        return
    if len(new) != 64:
        raise SystemExit("Need 64 unique runs")
    check_provenance(manifests)
    report = summary(old, new)
    report += "\nSource commits by shard\n"
    for m in manifests:
        report += f"Shard {m['shard']}: {m['commit']}\n"
    if len({m["commit"] for m in manifests}) > 1:
        report += "Only the shard status table in LAMBDA_ONE.md differs between revisions.\n"
    print(report)
    destination = options.folder / "lambda_one_summary.txt"
    if destination.exists() and destination.read_text() == report:
        return
    with destination.open("x") as stream:
        stream.write(report)


if __name__ == "__main__":
    main()
