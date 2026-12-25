"""Smoke-test, run, or merge the five PACS pair-content shards."""

import argparse
from contextlib import ExitStack
import hashlib
from io import BytesIO
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

if __package__:
    from . import run_fixes
else:
    import run_fixes
from tgp.train import get_args, run_dir, train

ROOT = Path(run_fixes.ROOT)
STAGE = "pair_content"
SHARDS = run_fixes.PAIR_CONTENT_SHARDS
ARCHIVE_BASE = Path("results/fixes")
CONFIG_PATHS = {"device", "features", "out_dir"}


def expected_results(shard, base=ARCHIVE_BASE):
    jobs = run_fixes.build(STAGE, str(base))[shard::SHARDS]
    return {Path(run_dir(args)) / "result.json": args for args in map(get_args, jobs)}


def verify_result(raw, args, diagnostics):
    result = json.loads(raw)
    config = result["config"]
    mismatch = [key for key, value in vars(args).items()
                if key not in CONFIG_PATHS and config.get(key) != value]
    if mismatch:
        raise ValueError(f"Mismatched settings: {', '.join(mismatch)}")
    history = result["history"]
    steps = sorted(set(range(args.eval_every, args.steps + 1, args.eval_every)) | {args.steps})
    if [row["step"] for row in history] != steps:
        raise ValueError("Incomplete evaluation history")
    if any(not math.isfinite(row[key]) for row in history for key in ("val", "test", "loss_cls", "loss_con")):
        raise ValueError("Non-finite evaluation or loss")
    if any(not 0 <= row[key] <= 1 for row in history for key in ("val", "test")):
        raise ValueError("Accuracy outside [0, 1]")
    best = max(history, key=lambda row: row["val"])
    summary = {"best_step": best["step"], "best_val": best["val"], "test_at_best_val": best["test"],
               "final_val": history[-1]["val"], "final_test": history[-1]["test"]}
    if any(result.get(k) != v for k, v in summary.items()):
        raise ValueError("Reported checkpoint or final accuracy disagrees with history")
    audit = result["pair_content"]
    counts = audit["pairs_per_step"]
    count = audit["candidate_pairs"]
    if (len(counts) != args.steps or any(type(n) is not int or not 0 <= n <= args.max_pairs for n in counts)
            or type(count) is not int or count <= 0 or sum(counts) != count):
        raise ValueError("Invalid candidate pair counts")
    if (type(audit["wrong_pairs"]) is not int or audit["wrong_pairs"] != count * args.corrupt
            or audit["wrong_pair_fraction"] != args.corrupt):
        raise ValueError("Observed wrong-pair fraction does not match the condition")
    weight = audit["mean_wrong_pair_weight"]
    # bounded_weights normalizes every nonempty batch to mean one.
    if (args.corrupt and (weight is None or not math.isclose(weight, 1, abs_tol=1e-5))) or (
            not args.corrupt and weight is not None):
        raise ValueError("Invalid wrong-pair weight")
    if audit["judge_images"] <= 0 or audit["target_eval_images"] - audit["judge_images"] not in (0, 1):
        raise ValueError("Invalid target half split")

    sampled = np.repeat(np.arange(0, args.steps, args.diag_every), counts[::args.diag_every])
    with np.load(BytesIO(diagnostics), allow_pickle=False) as data:
        fields = {"step", "cls", "sim", "util", "weight", "bad"}
        if set(data.files) != fields or len(data.files) != len(fields):
            raise ValueError("Invalid diagnostic fields")
        arrays = {key: data[key] for key in fields}
    if (not len(sampled) or result["diag_summary"]["n_pairs"] != len(sampled)
            or any(v.shape != sampled.shape or not np.isfinite(v).all() for v in arrays.values())
            or not np.array_equal(arrays["step"], sampled)
            or not np.all(arrays["bad"] == args.corrupt) or np.any(arrays["weight"] < 0)):
        raise ValueError("Diagnostics disagree with the pair audit")


def device_type(metadata):
    devices = metadata.get("devices")
    if (not isinstance(devices, list) or not devices or
            any(not isinstance(d, str) or not d.strip() or d != devices[0] for d in devices)):
        raise ValueError("Missing or mixed device types in shard")
    return devices[0]


def check_cache(path, expected_hash):
    with path.open("rb") as stream:
        actual_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual_hash != expected_hash.lower():
        raise ValueError(f"PACS cache SHA-256 mismatch: got {actual_hash}")
    print(f"PACS feature cache SHA-256: {actual_hash}", flush=True)
    return actual_hash


def smoke(features):
    with TemporaryDirectory(prefix="pair-content-smoke-") as tmp:
        jobs = run_fixes.build(STAGE, tmp)
        for argv in jobs[:4 * SHARDS:SHARDS]:
            args = get_args(argv + ["--features", str(features), "--steps", "20"])
            result = train(args)
            verify_result(json.dumps(result), args, (Path(run_dir(args)) / "diag.npz").read_bytes())
            print(f"{Path(args.out_dir).name}: wrong-pair fraction "
                  f"{result['pair_content']['wrong_pair_fraction']:.0%}", flush=True)


def run_shard(shard, out, features, feature_hash):
    import torch

    archive = out / f"pair_content_shard_{shard}.zip"
    if archive.exists():
        raise FileExistsError(f"Archive already exists: {archive}. Choose another --out directory.")
    changes = subprocess.check_output(
        ["git", "status", "--porcelain", "--", "PAIR_CONTENT.md", "scripts/pair_content.py",
         "scripts/run_fixes.py", "tgp"], cwd=ROOT, text=True,
    )
    if changes:
        raise ValueError("Commit the pair-content plan and training code before running a study shard")
    base = out / f"pair_content_shard_{shard}" / ARCHIVE_BASE
    base.mkdir(parents=True, exist_ok=True)
    gpu_count = torch.cuda.device_count()
    metadata = {
        "shard": shard,
        "feature_sha256": feature_hash,
        "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "devices": [torch.cuda.get_device_name(k) for k in range(gpu_count)] or ["CPU"],
        "torch_version": str(torch.__version__),
    }
    device_type(metadata)
    manifest = base.parent.parent / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_text()) != metadata:
        raise ValueError(f"Run inputs changed. Use a new output directory to preserve {manifest.parent}")
    if not manifest.exists():
        if any(base.rglob("result.json")):
            raise ValueError("Cannot resume results without their original manifest")
        with manifest.open("x") as stream:
            json.dump(metadata, stream, indent=2)
    print(json.dumps(metadata), flush=True)

    with ExitStack() as logs:
        workers = []
        gpus = max(gpu_count, 1)
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", ",".join(map(str, range(gpu_count)))).split(",")
        for k in range(gpus):
            subshard = f"{shard + SHARDS * k}/{SHARDS * gpus}"
            command = [sys.executable, "-u", str(ROOT / "scripts/run_fixes.py"), STAGE, "--base", str(base),
                       "--shard", subshard, "--extra", "--features", str(features)]
            log = logs.enter_context((out / f"pair_content_shard_{shard}_gpu{k}.log").open("a"))
            workers.append(subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                            env=dict(os.environ, CUDA_VISIBLE_DEVICES=visible[k] if gpu_count else "")))
        exits = [worker.wait() for worker in workers]
    if any(exits):
        raise ValueError(f"Training exit codes {exits}. See the shard logs in {out}")

    package(shard, base, manifest, archive)


def package(shard, base, manifest, archive):
    # A same-filesystem link publishes the complete ZIP atomically and cannot replace an existing one.
    with TemporaryDirectory(dir=archive.parent) as tmp:
        temporary = Path(tmp) / archive.name
        with ZipFile(temporary, "x", ZIP_DEFLATED) as z:
            z.write(manifest, "manifest.json")
            for path, args in expected_results(shard, base).items():
                raw = path.read_bytes()
                diag = path.with_name("diag.npz").read_bytes()
                verify_result(raw, args, diag)
                member = ARCHIVE_BASE / path.relative_to(base)
                z.writestr(member.as_posix(), raw)
                z.writestr(member.with_name("diag.npz").as_posix(), diag)
        os.link(temporary, archive)
    print(f"COMPLETE. Verified 32/32 results and wrote {archive}", flush=True)


def merge(archives, out, feature_hash):
    files = {}
    metadata_by_shard = {}
    for archive in archives:
        with ZipFile(archive) as z:
            names = z.namelist()
            if len(names) != len(set(names)) or z.testzip() is not None:
                raise ValueError(f"{archive}: duplicate or damaged members")
            metadata = json.loads(z.read("manifest.json"))
            shard = metadata["shard"]
            if shard not in range(SHARDS) or shard in metadata_by_shard:
                raise ValueError(f"{archive}: unexpected or duplicate shard {shard}")
            if metadata["feature_sha256"] != feature_hash.lower():
                raise ValueError(f"{archive}: unexpected feature cache checksum")
            expected = expected_results(shard)
            found = {Path(name) for name in names if name != "manifest.json"}
            allowed = set(expected) | {path.with_name("diag.npz") for path in expected}
            if set(names) != {"manifest.json"} | {path.as_posix() for path in allowed}:
                raise ValueError(f"{archive}: missing results or unexpected members")
            for path, args in expected.items():
                verify_result(z.read(path.as_posix()), args, z.read(path.with_name("diag.npz").as_posix()))
            files.update({out / path.relative_to(ARCHIVE_BASE): (archive, path.as_posix()) for path in found})
            metadata_by_shard[shard] = metadata
            print(f"{archive}: verified 32/32 results")
    if len({device_type(item) for item in metadata_by_shard.values()}) > 1:
        raise ValueError("Shard device types differ")
    if len({item["source_commit"] for item in metadata_by_shard.values()}) > 1:
        raise ValueError("Shard source commits differ")
    for path, (archive, name) in files.items():
        if path.exists():
            with ZipFile(archive) as z:
                if path.read_bytes() != z.read(name):
                    raise ValueError(f"Existing result differs: {path}")
    for archive in archives:
        with ZipFile(archive) as z:
            for path, (owner, name) in files.items():
                if owner == archive and not path.exists():
                    path.parent.mkdir(parents=True, exist_ok=True)
                    with path.open("xb") as stream:
                        stream.write(z.read(name))
    missing = sorted(set(range(SHARDS)) - metadata_by_shard.keys())
    if missing:
        print(f"Shards still missing: {missing}")
    else:
        print("Shards still missing: none")
        run_fixes.summary(STAGE, str(out))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for action in ("smoke", "run"):
        command = commands.add_parser(action)
        command.add_argument("--features", type=Path, required=True)
        command.add_argument("--feature-sha256", required=True)
        if action == "run":
            command.add_argument("--shard", type=int, choices=range(SHARDS), required=True)
            command.add_argument("--out", type=Path, default=Path("results/pair-content-shards"))
    command = commands.add_parser("merge")
    command.add_argument("archives", type=Path, nargs="+")
    command.add_argument("--feature-sha256", required=True)
    command.add_argument("--out", type=Path, default=ARCHIVE_BASE)
    args = parser.parse_args()
    try:
        if args.action == "merge":
            merge(args.archives, args.out, args.feature_sha256)
        else:
            features = args.features.resolve()
            feature_hash = check_cache(features, args.feature_sha256)
            if args.action == "smoke":
                smoke(features)
            else:
                run_shard(args.shard, args.out.resolve(), features, feature_hash)
    except (ValueError, OSError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
