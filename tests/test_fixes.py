"""Checks for the corrected options. No dataset or GPU needed:  python -m pytest tests/test_fixes.py"""
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from tgp.data import reserve_probe_images
from tgp.losses import corrupt_pairs, gated_weights, pair_losses, select_hard_pairs
from tgp.model import AdapterNet
from tgp.utility import pair_utilities, pair_utilities_explicit, probe_gradient


def setup():
    torch.manual_seed(0)
    model = AdapterNet(in_dim=20, hid_dim=16, out_dim=12, proj_dim=8).double()
    x, y = torch.randn(24, 20).double(), torch.randint(0, 3, (24,))
    dom = torch.tensor([0] * 12 + [1] * 12)
    z = F.normalize(model.proj(model.adapter(x)), dim=1).detach()
    pairs, _ = select_hard_pairs(z, y, dom, 0, 1, 10)
    return model, x, y, z, pairs


def test_neg_denominator_matches_definition():
    _, _, y, z, pairs = setup()

    def one(i, j):
        s = z @ z[i] / 0.1
        return torch.logsumexp(torch.cat([s[j:j + 1], s[y != y[i]]]), 0) - s[j]

    expected = torch.stack([(one(i, j) + one(j, i)) / 2 for i, j in pairs.tolist()])
    assert torch.allclose(pair_losses(z, pairs, 0.1, y), expected)


def test_utilities_match_explicit_gradients():
    model, x, y, _, pairs = setup()
    g = probe_gradient(model, x[:9], y[:9])
    for labels in (None, y):
        assert torch.allclose(pair_utilities(model, x, pairs, g, 0.1, labels),
                              pair_utilities_explicit(model, x, pairs, g, 0.1, labels))


def test_gated_weights_are_bounded_and_switch_off():
    for k in range(65):
        u = -torch.rand(64) - 0.1
        u[:k] = torch.rand(k) + 0.1
        w = gated_weights(u, 0.0, 3.0)
        assert w.max() <= 3.0 and (k > 0 or w.sum() == 0)


def test_reserved_images_leave_training():
    class Bank:
        train_idx = {0: torch.arange(100), 1: torch.arange(100, 150)}
    bank = Bank()
    reserved = reserve_probe_images(bank, 0.2)
    assert [len(reserved[d]) for d in (0, 1)] == [20, 10]
    for d in (0, 1):
        assert not torch.isin(reserved[d], bank.train_idx[d]).any()


def test_corrupted_partners_are_wrong_class():
    _, _, y, _, pairs = setup()
    new, bad = corrupt_pairs(pairs, y, torch.arange(12, 24), 1.0, torch.Generator().manual_seed(0))
    assert bad.all() and (y[new[:, 0]] != y[new[:, 1]]).all()
