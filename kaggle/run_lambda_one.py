"""Run one matched lambda-one shard on two T4s. See LAMBDA_ONE.md."""
import argparse
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import lambda_one as study
from tgp.train import run_dir, train


def smoke():
    """Check matched sampling and replay each weighting decision before the sweep."""
    import numpy as np
    import torch
    from tgp.images import ImageBank
    from tgp.losses import bounded_weights

    sample = ImageBank.sample
    batches = []

    def capture(bank, domain, *args, **kwargs):
        batch = sample(bank, domain, *args, **kwargs)
        batches.append((domain, batch[0].tolist()))
        return batch

    with TemporaryDirectory() as tmp, patch.object(ImageBank, "sample", capture):
        for args in list(study.jobs(0))[:2]:
            args.steps = 4
            args.diag_every = args.eval_every = 1
            args.out_dir = str(Path(tmp) / args.out_dir)
            result = train(args)
            if not all(np.isfinite(h[k]) for h in result["history"] for k in ("loss_cls", "loss_con")):
                raise ValueError("Non-finite smoke loss")
            diag = Path(run_dir(args)) / "diag.npz"
            study.verify_diag(diag.read_bytes(), result)
            generator = torch.Generator(device=args.device).manual_seed(args.seed + 20_000)
            with np.load(diag) as data:
                for step in range(args.steps):
                    mask = data["step"] == step
                    scores = torch.as_tensor(data["util"][mask], device=args.device)
                    expected = bounded_weights(scores, args.floor, args.clip)
                    if args.method == "tgp_shuffled":
                        order = torch.randperm(len(scores), generator=generator, device=args.device)
                        expected = expected[order]
                    np.testing.assert_allclose(data["weight"][mask], expected.cpu().numpy(), atol=1e-6)
    if len(batches) != 32 or batches[:16] != batches[16:]:
        raise ValueError("Source batches or probes differ between methods")
    print("Smoke passed for both methods", flush=True)


def run_worker(shard, gpu, out, study=study):
    import torch

    if torch.cuda.device_count() != 1:
        raise RuntimeError("Each worker requires exactly one visible GPU")
    for args in study.jobs(shard, gpu):
        destination = out / run_dir(args)
        if destination.exists():
            record = study.verify((destination / "result.json").read_bytes(), args)
            if args.method != "erm":
                study.verify_diag((destination / "diag.npz").read_bytes(), record)
            print("Verified existing", study.key(args), flush=True)
            continue
        if (ROOT / "PAUSE").exists():
            raise SystemExit("Paused before training the next run")
        print("Training", study.key(args), flush=True)
        # Publish the result and its diagnostics together only after both pass.
        destination.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=out) as tmp:
            args.out_dir = str(Path(tmp) / args.out_dir)
            train(args)
            source = Path(run_dir(args))
            record = study.verify((source / "result.json").read_bytes(), args)
            if args.method != "erm":
                study.verify_diag((source / "diag.npz").read_bytes(), record)
            source.rename(destination)


def package(shard, folder, archive, study=study):
    with TemporaryDirectory(dir=archive.parent) as tmp:
        staged = Path(tmp) / archive.name
        with ZipFile(staged, "x", ZIP_DEFLATED) as z:
            z.write(folder / "manifest.json", "manifest.json")
            for args in study.jobs(shard):
                files = ("result.json",) if args.method == "erm" else ("result.json", "diag.npz")
                for name in files:
                    member = Path(run_dir(args)) / name
                    z.write(folder / member, member.as_posix())
        study.read_shard(staged, shard)
        os.link(staged, archive)


def file_hash(path):
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(2**20), b""):
            digest.update(block)
    return digest.hexdigest()


def launch(shard, out, *, study=study, prefix="lambda_one", script=__file__,
           extra_metadata=None, flags=()):
    import torch

    archive = out / f"{prefix}_shard_{shard}.zip"
    if archive.exists():
        study.read_shard(archive, shard)
        print(f"COMPLETE. Verified existing {archive}")
        return
    devices = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    if len(devices) != 2 or any("T4" not in name for name in devices):
        raise SystemExit(f"Select T4 x2. Found {devices}")
    if subprocess.check_output(["git", "status", "--porcelain", "--", "scripts", "tgp", "kaggle",
                                "LAMBDA_ONE.md", "tests", "configs/positive_negative", "DINO_NEGATIVES.md"]):
        raise SystemExit("Commit the experiment plan and code before production training")
    subprocess.run([sys.executable, "-m", "pytest", "tests", "-q"], check=True)
    images = ROOT / "data/pacs_images.pt"
    if not images.exists():
        subprocess.run([sys.executable, "scripts/prepare_images.py"], check=True)
    subprocess.run([sys.executable, "-u", str(Path(script).resolve()), *flags, "--smoke"], check=True)
    extra = extra_metadata(images) if extra_metadata else {}
    metadata = dict(shard=shard, devices=devices, torch=str(torch.__version__), cuda=torch.version.cuda,
                    images_sha256=file_hash(images), **extra, runs=[list(study.key(a)) for a in study.jobs(shard)],
                    commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip())
    folder = archive.with_suffix("")
    folder.mkdir(parents=True, exist_ok=True)
    manifest = folder / "manifest.json"
    if manifest.exists():
        if json.loads(manifest.read_text()) != metadata:
            raise ValueError("Run inputs changed. Resume with the original inputs or choose a fresh --out")
    else:
        if any(folder.iterdir()):
            raise ValueError("Cannot identify existing runs without a manifest")
        with manifest.open("x") as stream:
            json.dump(metadata, stream, indent=2)
    print(metadata, flush=True)
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "0,1").split(",")
    with ExitStack() as stack:
        workers = []
        for gpu in range(2):
            log = stack.enter_context((out / f"{archive.stem}_gpu{gpu}.log").open("a"))
            command = [sys.executable, "-u", str(Path(script).resolve()), *flags, "--shard", str(shard),
                       "--worker", str(gpu), "--out", str(folder)]
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=visible[gpu])
            workers.append(subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT))
        codes = [worker.wait() for worker in workers]
    if any(codes):
        raise SystemExit(f"Worker exits {codes}. Check {archive.stem}_gpu*.log and resume the same shard.")
    package(shard, folder, archive, study)
    print(f"COMPLETE. Verified {len(metadata['runs'])} runs in {archive}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--shard", type=int, choices=range(study.SHARDS))
    mode.add_argument("--smoke", action="store_true")
    parser.add_argument("--out", type=Path, default=Path("/kaggle/working") if Path("/kaggle").exists()
                        else ROOT / "results/lambda_one_shards")
    parser.add_argument("--worker", type=int, choices=(0, 1), help=argparse.SUPPRESS)
    args = parser.parse_args()
    out = args.out.resolve()
    os.chdir(ROOT)
    if args.smoke:
        smoke()
    elif args.worker is None:
        launch(args.shard, out)
    else:
        run_worker(args.shard, args.worker, out)


if __name__ == "__main__":
    main()
