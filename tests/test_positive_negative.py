"""Offline checks only. No DINO downloads, real PACS training or Kaggle requests."""
from collections import Counter
from io import BytesIO
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
import pytest
import torch
from torch.nn import functional as F
from torchvision import models

from scripts import positive_negative as plan
from tgp import images
from tgp.ablation import CACHE, DINO, REVISION, NegativeQueue, image_hash, load_dino
from tgp.losses import pair_losses
from tgp.model import AdapterNet
from tgp.train import run_dir
from tgp.utility import pair_utilities, pair_utilities_explicit, probe_gradient

sys.path.insert(0, str(plan.ROOT / "kaggle"))
import run_positive_negative as runner


def test_grid():
    paths, accounts = set(), Counter()
    for name in plan.SETUPS:
        study = plan.Study(name)
        assert len(plan.check_grid(study)) == 160
        for i, size in enumerate([35, 35, 30, 30, 30]):
            jobs = list(study.jobs(i))
            assert len(jobs) == size
            accounts[study.config["shards"][str(i)]["account"]] += size
            for a in jobs:
                assert (4*a.seed + plan.base.DOMAINS.index(a.target)) % 5 == i
                assert a.probe_holdout == .2 and a.max_pairs == 64 and a.fix_sampling
                assert a.steps == 5000 and a.finetune == "all" and a.denominator == "neg"
                if a.method == "erm":
                    assert not hasattr(a, "queue") and not hasattr(a, "pos_source")
                else:
                    assert a.lam in (.1, 1.) and a.floor == 0 and a.clip == 3
                paths.add(run_dir(a))
    assert len(paths) == 480 and sorted(accounts.values()) == [240, 240]


def test_account_commands(monkeypatch, capsys):
    for account, count in zip(plan.ACCOUNTS, (7, 8)):
        monkeypatch.setattr(sys, "argv", ["plan", "--commands", account])
        plan.main()
        lines = capsys.readouterr().out.splitlines()
        assert len(set(lines)) == count and all(f"--account {account} " in line for line in lines)
    monkeypatch.setattr(sys, "argv", ["run", "--account", plan.ACCOUNTS[1], "--setup", "both", "--shard", "0"])
    with pytest.raises(SystemExit, match="2"):
        runner.main()


def test_fifo_and_gradients():
    torch.manual_seed(42)
    queue = NegativeQueue(4096)
    old = torch.randn(4100, 8, dtype=torch.double, requires_grad=True)
    idx = torch.arange(4100)
    for sl in (slice(0, 4000), slice(4000, None)):
        queue.push(old[sl], idx[sl] % 3, idx[sl] % 4)
    assert torch.equal(queue.entries[0], old[4:])
    current = torch.randn(4, 8, dtype=torch.double, requires_grad=True)
    x, y = queue.pool(current, torch.tensor([0, 1, 0, 1]), 2)
    assert torch.equal(x[4:], old[(idx >= 4) & (idx % 4 != 2)])
    pairs = torch.tensor([[0, 2], [1, 3]])
    model = AdapterNet(in_dim=8, hid_dim=12, out_dim=8, proj_dim=4).double()
    z = F.normalize(model.proj(model.adapter(x)), dim=1)
    pair_losses(z, pairs, .1, y, 4).sum().backward()
    assert old.grad is None and current.grad.abs().sum() > 0
    small, labels = x[:18].detach(), y[:18]
    vec = z[:18].detach().requires_grad_()
    fast = pair_losses(vec, pairs, .1, labels, 4)
    full = pair_losses(vec, pairs, .1, labels)
    torch.testing.assert_close(fast, full)
    torch.testing.assert_close(torch.autograd.grad(fast.sum(), vec)[0],
                               torch.autograd.grad(full.sum(), vec)[0])
    g = probe_gradient(model, small[5:9], labels[5:9])
    torch.testing.assert_close(pair_utilities(model, small, pairs, g, .1, labels, 4),
                               pair_utilities_explicit(model, small, pairs, g, .1, labels))


def test_synthetic_smoke(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    plan.templates.cache_clear()
    monkeypatch.setattr(images, "OUT", 32)
    resnet = models.resnet18
    monkeypatch.setattr(models, "resnet18", lambda weights: resnet(weights=None))
    Path("data").mkdir()
    idx = torch.arange(280)
    data = dict(images=torch.randint(256, (280, 3, 32, 32), dtype=torch.uint8),
                labels=idx % 7, domains=idx // 7 % 4, is_val=idx < 56)
    torch.save(data, "data/pacs_images.pt")
    cache = dict(model=DINO, revision=REVISION, images_sha256=image_hash(data["images"]),
                 labels=data["labels"], domains=data["domains"],
                 features=F.normalize(torch.randn(280, 768), dim=1))
    torch.save(cache, CACHE)
    bank = images.ImageBank("data/pacs_images.pt", "sketch", "cpu")
    assert torch.equal(load_dino(CACHE, bank), cache["features"])
    bank.images[0, 0, 0, 0] ^= 1
    with pytest.raises(ValueError, match="DINO cache"):
        load_dino(CACHE, bank)
    runner.smoke(plan.Study("both"))
    plan.templates.cache_clear()


def test_archive_roundtrip(tmp_path, monkeypatch):
    old, strong, historical = plan.references()
    stream = BytesIO()
    np.savez(stream, step=np.arange(0, 5000, 50), cls=np.zeros(100), sim=np.zeros(100),
             util=np.ones(100), weight=np.ones(100), bad=np.zeros(100))
    for name in plan.SETUPS:
        study = plan.Study(name)
        for i in range(5):
            folder = tmp_path / f"{name}_{i}"
            folder.mkdir()
            plan_rows = list(study.jobs(i))
            meta = dict(historical, shard=i, setup=name, account=study.account(i), runs=[study.key(a) for a in plan_rows])
            if study.dino:
                meta.update(dino_revision=REVISION, dino_sha256="d"*64)
            (folder / "manifest.json").write_text(json.dumps(meta))
            for args in plan_rows:
                path = folder / run_dir(args)
                path.mkdir(parents=True)
                row = dict(old[plan.base.key(args)], config=dict(vars(args), device="cuda"))
                if args.method != "erm":
                    row["history"] = [dict(h, negatives=2400 if args.queue else 54, adapter_ratio=1.)
                                      for h in row["history"]]
                    row["diag_summary"] = {"n_pairs": 100}
                    (path / "diag.npz").write_bytes(stream.getvalue())
                (path / "result.json").write_text(json.dumps(row))
            archive = tmp_path / f"{study.prefix}_shard_{i}.zip"
            runner.launcher.package(i, folder, archive, study)
    monkeypatch.setattr(sys, "argv", ["positive_negative", "--folder", str(tmp_path)])
    plan.main()
    text = (tmp_path / "positive_negative_summary.txt").read_text()
    assert text.count("Interaction:") == 2
    assert "original | 0-7 | 1 | 81.75 | 81.84 | 81.64" in text
    assert "dino | 0-2 | 0.1 | 81.54 | 82.09 | 82.87" in text
    assert "both | 3-7 | 0.1 | 81.87 | 82.24 | 81.89" in text
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(runner.launcher, "train", lambda a: pytest.fail("retrained"))
    for gpu in (0, 1):
        runner.launcher.run_worker(i, gpu, folder, study)
    with ZipFile(archive, "a") as z:
        z.writestr("unexpected", "invalid")
    with pytest.raises(ValueError, match="unexpected ZIP"):
        study.read_shard(archive, i)
