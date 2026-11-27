"""Checks that the JVP utility equals explicit per-pair gradient dot products,
and that bounded weights behave as specified.

    python -m pytest tests -q      (or: python tests/test_utility.py)
"""
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tgp.losses import bounded_weights, select_hard_pairs  # noqa: E402
from tgp.model import AdapterNet  # noqa: E402
from tgp.utility import pair_utilities, pair_utilities_explicit, probe_gradient  # noqa: E402


def test_jvp_matches_explicit():
    torch.manual_seed(0)
    model = AdapterNet().double()
    x = torch.randn(32, 512, dtype=torch.float64).relu()
    y = torch.randint(0, 3, (32,))
    dom = torch.tensor([0] * 16 + [1] * 16)
    z = F.normalize(model.proj(model.adapter(x)), dim=1)
    pairs, _ = select_hard_pairs(z, y, dom, 0, 1, max_pairs=20)
    assert len(pairs) > 0
    g = probe_gradient(model, torch.randn(16, 512, dtype=torch.float64).relu(), torch.randint(0, 7, (16,)))
    u_fast = pair_utilities(model, x, pairs, g, tau=0.1)
    u_ref = pair_utilities_explicit(model, x, pairs, g, tau=0.1)
    assert torch.allclose(u_fast, u_ref, rtol=1e-6, atol=1e-10), (u_fast, u_ref)


def test_bounded_weights():
    w = bounded_weights(torch.tensor([-1.0, 0.0, 1.0, 100.0]), floor=0.2, clip=3.0)
    assert torch.isclose(w.mean(), torch.tensor(1.0))
    assert w[0] == w[1] and w[1] < w[2] < w[3]          # non-positive utility -> floor only
    assert w.max() / w.min() <= (0.2 + 0.8 * 3.0) / 0.2 + 1e-5  # bounded ratio
    assert torch.equal(bounded_weights(torch.tensor([-1.0, -2.0]), 0.2, 3.0), torch.ones(2))


if __name__ == "__main__":
    test_jvp_matches_explicit()
    test_bounded_weights()
    print("ok")
