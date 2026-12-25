"""Checks for the theory-test options. No dataset or GPU needed:  python -m pytest tests/test_theory.py"""
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from tgp.losses import gated_weights, pair_losses, select_hard_pairs
from tgp.model import AdapterNet
from tgp.utility import pair_grad_norms, pair_utilities, probe_gradient


def setup():
    torch.manual_seed(0)
    model = AdapterNet(in_dim=20, hid_dim=16, out_dim=12, proj_dim=8).double()
    x, y = torch.randn(40, 20).double(), torch.randint(0, 3, (40,))
    dom = torch.tensor([0] * 20 + [1] * 20)
    z = F.normalize(model.proj(model.adapter(x)), dim=1)
    pairs, _ = select_hard_pairs(z, y, dom, 0, 1, 30)
    params = list(model.adapter.parameters())
    losses = pair_losses(z, pairs, 0.1, y)
    G = torch.stack([torch.cat([g.reshape(-1) for g in torch.autograd.grad(l, params, retain_graph=True)])
                     for l in losses])
    return model, x, y, pairs, G


def test_grad_norms_match_autograd():
    model, x, y, pairs, G = setup()
    assert torch.allclose(pair_grad_norms(model, x, pairs, 0.1, y), G.norm(dim=1))


def test_proposition_1_identity():
    model, x, y, pairs, G = setup()
    g = probe_gradient(model, torch.randn(50, 20).double(), torch.randint(0, 3, (50,)))
    c = torch.cat([v.reshape(-1) for v in g.values()])
    u = pair_utilities(model, x, pairs, g, 0.1, y)
    pos = u.clamp(min=0)
    step = ((pos / pos.mean())[:, None] * G).mean(0)
    M = G[u > 0].T @ G[u > 0] / len(u)
    assert torch.allclose(step, M @ c / pos.mean())
    assert (gated_weights(u, 0.0, 3.0)[:, None] * G).mean(0) @ c >= 0


def test_proposition_7_noise_judge_prefers_large_gradients():
    G = setup()[-1]
    u = G @ torch.randn(G.shape[1], 20000, generator=torch.Generator().manual_seed(1)).double()
    mean_pos = u.clamp(min=0).mean(1)
    assert torch.allclose(mean_pos, G.norm(dim=1) / (2 * torch.pi) ** 0.5, rtol=0.05)
