"""Flipped judge labels touch only the judge; judge_ce trains on exactly the judge images TGP would see."""
import json
import os

import torch

import tgp.train as T
from test_dial import feats  # noqa: F401  (synthetic PACS-like features)
from tgp.data import FeatureBank, reserve_probe_images

BASE = ["--target", "sketch", "--steps", "20", "--eval_every", "10", "--device", "cpu", "--fix_sampling", "--probe_holdout", "0.2", "--probe_size", "32",
        "--denominator", "neg", "--lam", "1.0", "--floor", "0", "--oracle_split", "--log_judge_loss"]


def go(feats, out, *extra):  # noqa: F811
    a = T.get_args([*BASE, "--features", feats, "--out_dir", str(out), *extra])
    T.train(a)
    return json.load(open(os.path.join(T.run_dir(a), "result.json")))


def test_flips_are_exact_nested_and_only_on_judge_images(feats):  # noqa: F811
    bank = FeatureBank(feats, "sketch", "cpu")
    pools = reserve_probe_images(bank, 0.2)
    y = bank.labels
    y2, y4 = (T.flip_judge_labels(y, pools, q, 7, 5) for q in (0.2, 0.4))
    for new, q in ((y2, 0.2), (y4, 0.4)):
        assert int((new != y).sum()) == sum(round(q * len(v)) for v in pools.values())
        rest = torch.ones(len(y), dtype=torch.bool)
        rest[torch.cat(list(pools.values()))] = False
        assert torch.equal(new[rest], y[rest])
    assert torch.equal(y4[y2 != y], y2[y2 != y])
    assert not torch.isin(torch.cat(list(pools.values())), torch.cat([*bank.train_idx.values(), bank.val_idx, bank.test_idx])).any()


def test_who_feels_the_flips(feats, tmp_path):  # noqa: F811
    acc = lambda r: [(h["val"], h["test"], h["loss_cls"]) for h in r["history"]]  # noqa: E731
    rand = ["--method", "oracle", "--oracle_mix", "0"]
    a, b = go(feats, tmp_path / "a", *rand), go(feats, tmp_path / "b", *rand, "--judge_flip", "0.4")
    assert acc(a) == acc(b) and a["history"][-1]["judge_loss"] != b["history"][-1]["judge_loss"]
    assert a["history"][-1]["judge_loss_true"] == b["history"][-1]["judge_loss_true"]
    for m in ("tgp", "judge_ce"):
        a, b = go(feats, tmp_path / m, "--method", m), go(feats, tmp_path / (m + "4"), "--method", m, "--judge_flip", "0.4")
        assert acc(a) != acc(b)
    erm, zero = go(feats, tmp_path / "e", "--method", "erm"), go(feats, tmp_path / "z", "--method", "judge_ce", "--lam", "0")
    assert acc(erm) == acc(zero)


def test_judge_ce_uses_tgps_judge_images(feats, tmp_path, monkeypatch):  # noqa: F811
    seen = {}
    real = FeatureBank.sample
    for m in ("tgp", "judge_ce"):
        log = seen[m] = []

        def sample(self, domain, n, gen, exclude=None, pool=None):
            out = real(self, domain, n, gen, exclude, pool)
            if pool is not None:
                log.append(out[0])
            return out
        monkeypatch.setattr(FeatureBank, "sample", sample)
        go(feats, tmp_path / m, "--method", m)
        monkeypatch.undo()
    assert len(seen["tgp"]) == 20 and all(torch.equal(p, q) for p, q in zip(seen["tgp"], seen["judge_ce"]))
