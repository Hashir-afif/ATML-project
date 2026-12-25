"""The target-label control uses exactly the labelled half, and logging the agreement never changes training."""
import json
import os

import pytest
import torch

from same import same
from tgp.train import get_args, run_dir, train


@pytest.fixture(scope="module")
def feats(tmp_path_factory):
    g = torch.Generator().manual_seed(0)
    n = 4 * 7 * 30
    y, d = torch.arange(n) % 7, (torch.arange(n) // 7) % 4
    x = torch.randn(n, 512, generator=g) + 2 * torch.randn(7, 512, generator=g)[y] + torch.randn(4, 512, generator=g)[d]
    p = str(tmp_path_factory.mktemp("d") / "f.pt")
    torch.save({"clean": x, "aug": torch.stack([x + 0.3 * torch.randn(n, 512, generator=g) for _ in range(2)], 1), "labels": y,
                "domains": d, "is_val": torch.rand(n, generator=g) < 0.2}, p)
    return p


def go(feats, out, *extra):
    a = get_args(["--target", "sketch", "--features", feats, "--out_dir", str(out), "--steps", "20", "--eval_every", "10", "--device", "cpu",
                  "--fix_sampling", "--probe_holdout", "0.2", "--probe_size", "32", "--denominator", "neg", "--lam", "1.0", "--floor", "0", *extra])
    train(a)
    return json.load(open(os.path.join(run_dir(a), "result.json")))


def test_logging_does_not_change_training(feats, tmp_path):
    a = go(feats, tmp_path / "a", "--method", "tgp", "--oracle_split")
    b = go(feats, tmp_path / "b", "--method", "tgp", "--oracle_split", "--log_oracle_rho")
    assert same(a["history"], b["history"]) and "score_vs_oracle_rho" not in a and -1 <= b["score_vs_oracle_rho"] <= 1


def test_target_control_needs_the_split_and_uses_the_labels(feats, tmp_path):
    with pytest.raises(ValueError):
        go(feats, tmp_path / "x", "--method", "erm_target")
    erm = go(feats, tmp_path / "e", "--method", "erm", "--oracle_split")
    zero = go(feats, tmp_path / "z", "--method", "erm_target", "--oracle_split", "--lam", "0")
    ctrl = go(feats, tmp_path / "c", "--method", "erm_target", "--oracle_split")
    assert same(*([{"test": h["test"], "loss_cls": h["loss_cls"]} for h in r["history"]] for r in (erm, zero)))
    assert ctrl["final_test"] > erm["final_test"] or ctrl["history"][-1]["loss_con"] < zero["history"][-1]["loss_con"]
