"""Matched sharding, baseline reuse, full-backbone smoke and archive regressions."""
import importlib.util
from itertools import product
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
import pytest
import torch
from torchvision import models

from scripts import lambda_one as study
from tgp import images

spec = importlib.util.spec_from_file_location("run_lambda_one", study.ROOT / "kaggle/run_lambda_one.py")
launcher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launcher)


def test_grid():
    seen = []
    for shard, size in enumerate([7, 7, 6, 6, 6]):
        left, right = [list(study.jobs(shard, gpu)) for gpu in (0, 1)]
        assert len(left) == len(right) == size
        for i, (a, b) in enumerate(zip(left, right)):
            assert a.method == study.METHODS[i % 2] and a.method != b.method
            assert (a.seed, a.target) == (b.seed, b.target)
            assert (4 * a.seed + study.DOMAINS.index(a.target)) % 5 == shard
            for args in (a, b):
                assert args.lam == 1 and args.finetune == "all" and args.backbone == "resnet18"
                assert args.steps == 5000 and not args.oracle_split and args.fix_sampling
                seen.append(study.key(args))
    assert sorted(seen) == sorted(product(study.METHODS, study.DOMAINS, range(8)))


def test_smoke(tmp_path, monkeypatch):
    # Keep the real fine-tuning loop and ResNet, using tiny synthetic images and offline weights.
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(images, "OUT", 32)
    resnet = models.resnet18
    monkeypatch.setattr(models, "resnet18", lambda weights: resnet(weights=None))
    n = 4 * 7 * 10
    index = torch.arange(n)
    Path("data").mkdir()
    torch.save(dict(images=torch.randint(256, (n, 3, 32, 32), dtype=torch.uint8),
                    domains=index // 7 % 4, labels=index % 7, is_val=index < 56), "data/pacs_images.pt")
    launcher.smoke()


def test_provenance():
    a, b = sorted(study.STUDY_COMMITS)
    first = dict(commit=a, torch="2.11", cuda="13", images_sha256="a" * 64)
    second = dict(first, commit=b)
    study.check_provenance([first, second])
    for field in first:
        with pytest.raises(ValueError, match="Inconsistent"):
            study.check_provenance([first, {**second, field: "0" * len(first[field])}])


def test_merge(tmp_path, monkeypatch):
    old = study.baselines()
    np.testing.assert_allclose(study.accuracy(old, "tgp")[3:].mean(), 81.89, atol=0.005)
    for shard in range(5):
        folder = tmp_path / str(shard)
        folder.mkdir()
        archive = tmp_path / f"lambda_one_shard_{shard}.zip"
        planned = list(study.jobs(shard))
        meta = dict(shard=shard, runs=[study.key(a) for a in planned], devices=["Tesla T4"] * 2,
                    torch="test", cuda="test", images_sha256="a" * 64, commit="b" * 40)
        (folder / "manifest.json").write_text(json.dumps(meta))
        for args in planned:
            path = folder / study.run_dir(args)
            path.mkdir(parents=True)
            result = old[study.key(args)].copy()
            result["config"] = dict(vars(args), device="cuda")
            result["diag_summary"] = {"n_pairs": 100}
            (path / "result.json").write_text(json.dumps(result))
            np.savez(path / "diag.npz", step=np.arange(0, 5000, 50), cls=np.zeros(100),
                     sim=np.zeros(100), util=np.ones(100), weight=np.ones(100), bad=np.zeros(100))
        launcher.package(shard, folder, archive)
        with pytest.raises(FileExistsError):
            launcher.package(shard, folder, archive)
    monkeypatch.setattr(sys, "argv", ["lambda_one.py", "--folder", str(tmp_path)])
    study.main()
    summary = (tmp_path / "lambda_one_summary.txt").read_text()
    assert "Interaction" in summary and "+0.00 [+0.00, +0.00]" in summary
    study.main()
    # Resume validates every finished record and skips training.
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(launcher, "train", lambda args: pytest.fail("retrained a completed run"))
    launcher.run_worker(shard, 0, folder)
    launcher.run_worker(shard, 1, folder)
    (path / "diag.npz").unlink()
    with pytest.raises(FileNotFoundError):
        launcher.package(shard, folder, tmp_path / "missing.zip")
    assert not (tmp_path / "missing.zip").exists()
    with ZipFile(archive, "a") as z:
        z.writestr("extra", "invalid")
    with pytest.raises(ValueError, match="unexpected ZIP"):
        study.read_shard(archive, shard)
    result["best_step"] = -1
    with pytest.raises(ValueError, match="best_step"):
        study.verify(json.dumps(result), args)
