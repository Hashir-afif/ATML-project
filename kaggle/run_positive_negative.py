"""Two-worker launcher for the matched positive/negative ablations."""
import argparse
from functools import partial
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "kaggle"))
import run_lambda_one as launcher
from scripts import positive_negative as plan
from tgp.ablation import CACHE, REVISION
from tgp.images import ImageBank
from tgp.losses import bounded_weights
from tgp.train import run_dir, train


def metadata(study, account, images):
    _, _, previous = plan.references()
    if launcher.file_hash(images) != previous["images_sha256"]:
        raise ValueError("Use the same PACS image archive as lambda-one")
    info = dict(setup=study.name, account=account)
    if study.dino:
        info.update(dino_revision=REVISION, dino_sha256=launcher.file_hash(Path(CACHE)))
    return info


def smoke(study):
    sample = ImageBank.sample
    batches = []

    def capture(bank, domain, *args, **kwargs):
        batch = sample(bank, domain, *args, **kwargs)
        batches.append((domain, batch[0].tolist()))
        return batch

    template = next(plan.base.jobs(0))
    erm, *variants = list(study.jobs(0))[:5]
    with TemporaryDirectory() as tmp, patch.object(ImageBank, "sample", capture):
        for args in [erm, template, *variants]:
            batches.clear()
            args.steps = 4
            args.diag_every = args.eval_every = 1
            args.out_dir = str(Path(tmp) / args.out_dir)
            result = train(args)
            for h in result["history"]:
                if not all(np.isfinite(h[k]) for k in ("loss_cls", "loss_con")):
                    raise ValueError("Non-finite smoke loss")
            if args.method == "erm":
                reference = batches.copy()
                continue
            if len(batches) != 16 or [b for i, b in enumerate(batches) if i % 4 != 3] != reference:
                raise ValueError("Classification batches differ from ERM")
            if args is template:
                with_probes = batches.copy()
            elif batches != with_probes:
                raise ValueError("Probe batches differ from lambda-one")
            diag = Path(run_dir(args)) / "diag.npz"
            study.verify_diag(diag.read_bytes(), result)
            gen = torch.Generator(device=args.device).manual_seed(args.seed + 20_000)
            with np.load(diag) as d:
                for step in range(args.steps):
                    mask = d["step"] == step
                    scores = torch.as_tensor(d["util"][mask], device=args.device)
                    expected = bounded_weights(scores, args.floor, args.clip)
                    if args.method == "tgp_shuffled":
                        expected = expected[torch.randperm(len(scores), device=args.device, generator=gen)]
                    np.testing.assert_allclose(d["weight"][mask], expected.cpu().numpy(), atol=1e-6)
                if args.tag:
                    if not all(np.isfinite(h["adapter_ratio"]) for h in result["history"]):
                        raise ValueError("Non-finite adapter gradient ratio")
                    if (result["history"][-1]["negatives"] > 64) != bool(args.queue):
                        raise ValueError("Incorrect queue usage")
    print("Matched ERM batches, probes and weight permutations verified.")


def benchmark(study):
    with TemporaryDirectory() as tmp:
        times = {}
        for args in list(study.jobs(0))[:5]:
            args.steps = args.eval_every = 200
            args.out_dir = str(Path(tmp) / args.out_dir)
            result = train(args)
            times[args.method, args.lam] = result["ms_per_step"]
        for i in range(plan.SHARDS):
            loads = [sum(times[a.method, a.lam] for a in study.jobs(i, gpu)) for gpu in (0, 1)]
            print(f"Shard {i}: {max(loads) * 5000 / 3.6e6:.2f} h projected, excluding setup/evaluation")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--setup", choices=plan.SETUPS, required=True)
    parser.add_argument("--account", choices=plan.ACCOUNTS, help="Declared Kaggle owner for this shard")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--shard", type=int, choices=range(plan.SHARDS))
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--time", action="store_true")
    parser.add_argument("--out", type=Path, default=Path("/kaggle/working") if Path("/kaggle").exists()
                        else ROOT / "results/positive_negative_shards")
    parser.add_argument("--worker", type=int, choices=(0, 1), help=argparse.SUPPRESS)
    args = parser.parse_args()
    out = args.out.resolve()
    os.chdir(ROOT)
    study = plan.Study(args.setup)
    plan.check_grid(study)
    if args.shard is not None and args.account != study.account(args.shard):
        parser.error(f"Expected --account {study.account(args.shard)} for this shard")
    if args.smoke:
        smoke(study)
    elif args.time:
        benchmark(study)
    elif args.worker is not None:
        launcher.run_worker(args.shard, args.worker, out, study)
    else:
        launcher.launch(args.shard, out, study=study, prefix=study.prefix,
                        script=__file__, extra_metadata=partial(metadata, study, args.account),
                        flags=("--setup", args.setup, "--account", args.account))


if __name__ == "__main__":
    main()
