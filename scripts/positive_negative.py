"""Matched PACS ablations. List jobs with --dry or merge verified shard ZIPs."""
import argparse
from functools import lru_cache
from itertools import product
import json
import math
from pathlib import Path
import re
import sys
from zipfile import ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import lambda_one as base
from tgp.ablation import REVISION
from tgp.train import run_dir

SHARDS = 5
ACCOUNTS = ("mhyderchaudhry", "hyderchaudhry")
CONFIGS = ROOT / "configs/positive_negative"
SETUPS = ("dino", "queue", "both")
LAMBDAS = (0.1, 1.0)


@lru_cache(maxsize=1)
def templates():
    result = {}
    for argv in base.run_fixes.build("confirm", base.BASE):
        args = base.get_args(argv)
        result[args.method, args.target] = args
    return result


class Study:
    """One five-shard configuration using the same corrected training templates."""
    verify_diag = staticmethod(base.verify_diag)

    def __init__(self, name):
        if name not in SETUPS:
            raise ValueError(name)
        self.name = name
        self.prefix = f"positive_negative_{name}"
        self.config = json.loads((CONFIGS / f"{name}.json").read_text())
        self.dino = self.config["pos_source"] == "dino"
        if (self.config["pos_source"] != ("batch" if name == "queue" else "dino")
                or self.config["queue"] != (0 if name == "dino" else 4096)
                or tuple(self.config["lambdas"]) != LAMBDAS):
            raise ValueError("Configuration differs from the fixed study design")

    def account(self, shard):
        name = self.config["shards"][str(shard)]["account"]
        if name not in ACCOUNTS:
            raise ValueError("Unknown shard owner")
        return name

    def jobs(self, shard, gpu=None):
        if shard not in range(SHARDS) or gpu not in (None, 0, 1):
            raise ValueError("Invalid shard or GPU")
        for turn, index in enumerate(range(shard, 32, SHARDS)):
            seed, domain = divmod(index, len(base.DOMAINS))
            target = base.DOMAINS[domain]
            # Split each matched pair across workers and alternate the extra ERM job.
            if gpu is None or gpu == turn % 2:
                yield self.args("erm", target, seed, None)
            for j, lam in enumerate(self.config["lambdas"]):
                for slot, method in enumerate(base.METHODS):
                    if gpu is None or gpu == (slot + turn + j) % 2:
                        yield self.args(method, target, seed, lam)

    def args(self, method, target, seed, lam):
        opts = vars(templates()[method, target]).copy()
        if method != "erm":
            opts.update(lam=lam, pos_source=self.config["pos_source"], queue=self.config["queue"])
        group = "erm" if lam is None else f"lam{lam:g}"
        opts.update(seed=seed, tag=self.name, out_dir=f"{base.BASE}/{self.prefix}/{group}")
        return argparse.Namespace(**opts)

    @staticmethod
    def key(args):
        return (args.tag, None if args.method == "erm" else args.lam, *base.key(args))

    @staticmethod
    def verify(raw, args):
        result = base.verify(raw, args)
        if args.method == "erm":
            if ("diag_summary" in result or result["config"].get("queue")
                    or result["config"].get("pos_source", "batch") != "batch"
                    or any(h["loss_con"] != 0 for h in result["history"])):
                raise ValueError("ERM must not use pair training")
            return result
        for h in result["history"]:
            if not (0 < h["negatives"] <= 2 * args.batch_per_domain + args.queue
                    and math.isfinite(h["adapter_ratio"]) and h["adapter_ratio"] >= 0):
                raise ValueError("Invalid negative count or adapter gradient ratio")
            if args.queue and h["step"] >= 50 and h["negatives"] <= 64:
                raise ValueError("Expected many negatives after queue fill")
        return result

    def read_shard(self, path, shard):
        records = {}
        with ZipFile(path) as archive:
            m = json.loads(archive.read("manifest.json"))
            plan = list(self.jobs(shard))
            if (m["shard"] != shard or m["setup"] != self.name or m["account"] != self.account(shard)
                    or m["runs"] != [list(self.key(a)) for a in plan]
                    or not m["torch"] or not m["cuda"] or len(m["devices"]) != 2
                    or any("T4" not in d for d in m["devices"])
                    or not re.fullmatch("[a-f0-9]{40}", m["commit"])
                    or not re.fullmatch("[a-f0-9]{64}", m["images_sha256"])):
                raise ValueError("Unexpected manifest or shard assignments")
            if self.dino and (m["dino_revision"] != REVISION
                              or not re.fullmatch("[a-f0-9]{64}", m["dino_sha256"])):
                raise ValueError("Invalid DINO metadata")
            expected = ["manifest.json"]
            for args in plan:
                directory = Path(run_dir(args))
                result = (directory / "result.json").as_posix()
                expected.append(result)
                record = self.verify(archive.read(result), args)
                if args.method != "erm":
                    diag = (directory / "diag.npz").as_posix()
                    expected.append(diag)
                    self.verify_diag(archive.read(diag), record)
                records[self.key(args)] = record
            if sorted(expected) != sorted(archive.namelist()):
                raise ValueError("Duplicate or unexpected ZIP members")
        return m, records


def references():
    old = base.baselines()
    strong, manifests = {}, []
    for i in range(SHARDS):
        m, rows = base.read_shard(base.RESULTS / f"lambda_one_shard_{i}.zip", i)
        manifests.append(m)
        strong.update(rows)
    base.check_provenance(manifests)
    return old, strong, manifests[0]


def summary(old, strong, records):
    lines = ["PACS full fine-tuning, source-selected target accuracy (%)",
             "Study | Seeds | lambda | ERM | Shuffled | TGP | TGP - ERM | TGP - shuffled"]
    gaps, details = {}, []
    tables = {"original": {0.1: old, 1.: strong}}
    for name in SETUPS:
        tables[name] = {lam: {k[2:]: r for k, r in records.items()
                              if k[0] == name and k[1] in (None, lam)} for lam in LAMBDAS}
    for name, data in tables.items():
        erm = base.accuracy(data[0.1], "erm")
        for lam, rows in data.items():
            tgp, shuffled = (base.accuracy(rows, method) for method in base.METHODS)
            gap = (tgp - shuffled).mean(1)
            gaps[name, lam] = gap
            groups = [slice(0, 3), slice(3, 8), slice(0, 8)] if lam == 0.1 else [slice(0, 8)]
            for s in groups:
                lines.append(f"{name} | {s.start}-{s.stop-1} | {lam:g} | {erm[s].mean():.2f} | "
                             f"{shuffled[s].mean():.2f} | {tgp[s].mean():.2f} | "
                             f"{base.interval((tgp-erm)[s].mean(1))} | {base.interval(gap[s])}")
            details.append(f"\n{name} lambda {lam:g}, TGP - shuffled per seed (pp): "
                           + " ".join(f"{v:+.2f}" for v in gap))
            details.append("Shuffled - ERM: " + base.interval((shuffled-erm).mean(1)))
            for method, values in (("tgp", tgp), ("tgp_shuffled", shuffled), ("erm", erm)):
                details.append(f"{method}: " + " ".join(f"{v:.2f}" for v in values.mean(0)))
                if name == "original":
                    continue
                original = old if method == "erm" else tables["original"][lam]
                details.append("  Change from historical: " + base.interval(
                    (values - base.accuracy(original, method)).mean(1)))
                group = [r for k, r in rows.items() if k[0] == method]
                timing = np.mean([r["ms_per_step"] for r in group])
                details.append(f"  {timing:.2f} ms/step")
                if method != "erm":
                    neg, ratio = [np.mean([h[field] for r in group for h in r["history"]])
                                  for field in ("negatives", "adapter_ratio")]
                    details.append(f"  {neg:.1f} negatives, adapter ratio {ratio:.4f}")
    lines += ["", "Primary: both at lambda 1, TGP - shuffled. Other contrasts exploratory.",
              "Paired 95% t intervals over seed means (pp). Historical environments may differ."]
    for lam in LAMBDAS:
        lines.append(f"Change in weighting advantage vs original at lambda {lam:g}:")
        for name in SETUPS:
            lines.append(f"{name}: {base.interval(gaps[name, lam] - gaps['original', lam])}")
        interaction = gaps["both", lam] - gaps["dino", lam] - gaps["queue", lam] + gaps["original", lam]
        lines.append("Interaction: " + base.interval(interaction))
    return "\n".join(lines + ["", "Domain order: " + " ".join(base.DOMAINS)] + details) + "\n"


def check_grid(study, dry=False):
    variants = [(None, "erm"), *product(LAMBDAS, base.METHODS)]
    expected = {(study.name, lam, m, d, s) for lam, m in variants for d in base.DOMAINS for s in range(8)}
    work = []
    for i in range(SHARDS):
        assignment = study.config["shards"][str(i)]
        plan = list(study.jobs(i))
        workers = [list(study.jobs(i, gpu)) for gpu in (0, 1)]
        if (len(plan) != assignment["runs"] or abs(len(workers[0])-len(workers[1])) > 1
                or {study.key(a) for a in plan} != {study.key(a) for w in workers for a in w}):
            raise ValueError("Invalid GPU assignments")
        if dry:
            print(study.name, i, assignment["account"], len(plan), "runs")
            for gpu, jobs in enumerate(workers):
                print("GPU", gpu, [study.key(a) for a in jobs])
        work.extend(workers[0] + workers[1])
    if (len(work) != len(expected) or {study.key(a) for a in work} != expected
            or len(set(map(run_dir, work))) != len(expected)):
        raise ValueError("Missing or colliding assignments")
    return expected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry", action="store_true")
    mode.add_argument("--commands", choices=ACCOUNTS, help="Print assigned commands without executing")
    parser.add_argument("--folder", type=Path, default=base.RESULTS)
    opts = parser.parse_args()
    if opts.commands:
        for name in SETUPS:
            study = Study(name)
            check_grid(study)
            for i in range(SHARDS):
                if study.account(i) == opts.commands:
                    print(f"python -u kaggle/run_positive_negative.py --account {opts.commands} "
                          f"--setup {name} --shard {i}")
        return
    old, strong, historical = references()
    print(f"Verified {len(old)} historical and {len(strong)} lambda-one records")
    expected, records, provenance, caches = set(), {}, set(), set()
    for name in SETUPS:
        study = Study(name)
        expected.update(check_grid(study, opts.dry))
        if opts.dry:
            continue
        for i in range(SHARDS):
            path = opts.folder / f"{study.prefix}_shard_{i}.zip"
            if not path.exists():
                print("Missing", path.name, [study.key(a) for a in study.jobs(i)])
                continue
            m, rows = study.read_shard(path, i)
            provenance.add(tuple(m[k] for k in ("commit", "torch", "cuda", "images_sha256")))
            if study.dino:
                caches.add(m["dino_sha256"])
            if m["images_sha256"] != historical["images_sha256"]:
                raise ValueError("Image archive differs from lambda-one")
            records.update(rows)
    if opts.dry:
        print(len(expected), "unique new runs")
        return
    if records.keys() != expected or len(provenance) != 1 or len(caches) != 1:
        raise SystemExit("Incomplete or inconsistent sweep")
    report = summary(old, strong, records)
    print(report)
    path = opts.folder / "positive_negative_summary.txt"
    if not path.exists() or path.read_text() != report:
        with path.open("x") as stream:
            stream.write(report)


if __name__ == "__main__":
    main()
