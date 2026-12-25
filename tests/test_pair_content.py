"""Pair-content checks use synthetic features and temporary archives only."""
from itertools import product
import json
from pathlib import Path
from zipfile import ZipFile

import pytest
import torch

from scripts import pair_content as pc


def test_shard_grid():
    for shard in range(5):
        jobs = pc.expected_results(shard)
        assert len(jobs) == 32
        assert {(a.seed, a.target, a.oracle_mix, a.corrupt) for a in jobs.values()} == set(
            product([20 + shard, 25 + shard], pc.run_fixes.DOMAINS, [0, 1], [0, 1]))
        assert all(a.audit_pair_content and a.oracle_split and a.fix_sampling and a.lam == 1
                   and a.steps == 3000 and a.denominator == "neg" for a in jobs.values())


@pytest.fixture(scope="module")
def sample(tmp_path_factory):
    root = tmp_path_factory.mktemp("pair_content")
    features = root / "features.pt"
    n = 4 * 7 * 20
    x = torch.randn(n, 512, generator=torch.Generator().manual_seed(42))
    torch.save(dict(clean=x, aug=x[:, None], labels=torch.arange(n) % 7,
                    domains=torch.arange(n) // 7 % 4, is_val=torch.arange(n) < 112), features)
    jobs = pc.run_fixes.build(pc.STAGE, str(root))
    for job in jobs[:20:5]:
        args = pc.get_args(job + ["--features", str(features), "--steps", "6", "--eval_every", "3",
                                  "--diag_every", "2", "--device", "cpu"])
        result = pc.train(args)
        path = Path(pc.run_dir(args)) / "result.json"
        pc.verify_result(path.read_bytes(), args, path.with_name("diag.npz").read_bytes())
        assert result["pair_content"]["wrong_pair_fraction"] == args.corrupt
    return root, path, args


@pytest.mark.parametrize("field", ["best_val", "final_test", "final_val", "test_at_best_val",
                                   "candidate_pairs", "wrong_pairs", "pairs_per_step", "n_pairs"])
def test_inconsistent_results(sample, field):
    _, path, args = sample
    result = json.loads(path.read_bytes())
    if field == "pairs_per_step":
        result["pair_content"][field][0] += 1
    elif field == "n_pairs":
        result["diag_summary"][field] += 1
    else:
        owner = result if field in result else result["pair_content"]
        owner[field] += 1
    with pytest.raises(ValueError):
        pc.verify_result(json.dumps(result), args, path.with_name("diag.npz").read_bytes())


def test_archives(sample, tmp_path, monkeypatch):
    root, path, args = sample
    # Exercise the real packaging and merge paths with one short run per fixture ZIP.
    def expected(shard, base=pc.ARCHIVE_BASE):
        return {base / path.relative_to(root): args}

    monkeypatch.setattr(pc, "expected_results", expected)
    manifest = tmp_path / "manifest.json"
    out = tmp_path / "merged"
    archives = []
    for shard, device in enumerate(["CPU", "T4"]):
        manifest.write_text(json.dumps(dict(shard=shard, feature_sha256="a" * 64,
                                            source_commit="b" * 40, devices=[device])))
        archive = tmp_path / f"{shard}.zip"
        pc.package(shard, root, manifest, archive)
        before = archive.read_bytes()
        with pytest.raises(FileExistsError):
            pc.package(shard, root, manifest, archive)
        assert archive.read_bytes() == before
        archives.append(archive)
    with pytest.raises(ValueError, match="device types differ"):
        pc.merge(archives, out, "a" * 64)
    incomplete = tmp_path / "missing.zip"
    with ZipFile(archives[0]) as source, ZipFile(incomplete, "w") as dest:
        for name in source.namelist():
            if not name.endswith("diag.npz"):
                dest.writestr(name, source.read(name))
    with pytest.raises(ValueError, match="missing"):
        pc.merge([incomplete], out, "a" * 64)
    assert not out.exists()
    pc.merge(archives[:1], out, "a" * 64)
    assert (out / path.relative_to(root)).read_bytes() == path.read_bytes()


@pytest.mark.parametrize("devices", [None, [], [""], ["T4", "P100"]])
def test_invalid_devices(devices):
    with pytest.raises(ValueError):
        pc.device_type({"devices": devices})
