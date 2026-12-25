"""Weighting examples instead of pairs: usefulness, alignment and reach against explicit gradients, and nothing else changes."""
import json
import os

import pytest
import torch
import torch.nn.functional as F

import tgp.train as T
from test_dial import feats  # noqa: F401  (synthetic PACS-like features)
from same import same
from tgp.losses import pair_losses, select_hard_pairs
from tgp.model import AdapterNet
from tgp.utility import alignment, example_utilities, probe_gradient


def setup(n=24):
    torch.manual_seed(0)
    model = AdapterNet(in_dim=20, hid_dim=16, out_dim=12, proj_dim=8).double()
    x, y = torch.randn(n, 20).double(), torch.randint(0, 3, (n,))
    g = probe_gradient(model, torch.randn(50, 20).double(), torch.randint(0, 3, (50,)))
    return model, x, y, g


def explicit(model, losses):
    return torch.stack([torch.cat([g.reshape(-1) for g in torch.autograd.grad(one, list(model.adapter.parameters()), retain_graph=True)]) for one in losses])


def test_example_usefulness_matches_explicit_gradients():
    model, x, y, g = setup()
    A = explicit(model, [F.cross_entropy(model.classifier(model.adapter(x[i:i + 1])), y[i:i + 1]) for i in range(len(x))])
    c = torch.cat([v.reshape(-1) for v in g.values()])
    assert torch.allclose(example_utilities(model, x, y, g), A @ c)


@pytest.mark.parametrize("what", ["examples", "pairs"])
def test_cosine_and_reach_match_explicit_gradients(what):
    model, x, y, g = setup()
    h = model.adapter(x)
    if what == "examples":
        losses = F.cross_entropy(model.classifier(h), y, reduction="none")
    else:
        z = F.normalize(model.proj(h), dim=1)
        losses = pair_losses(z, select_hard_pairs(z, y, torch.tensor([0] * 12 + [1] * 12), 0, 1, 20)[0], 0.1, y)
    A, c = explicit(model, losses), torch.cat([v.reshape(-1) for v in g.values()])
    w = torch.rand(len(losses)).double()
    cos, reach = alignment(model, losses, w, g)
    G = w @ A
    fit = A.T @ torch.linalg.lstsq(A.T, c[:, None], driver="gelsd").solution
    assert abs(cos - (G @ c / G.norm() / c.norm()).item()) < 1e-9 and abs(reach - (fit.norm() / c.norm()).item()) < 1e-6
    assert abs(cos) <= reach <= 1 + 1e-9
    # a judge made of the items themselves is fully reachable
    own = dict(zip(g, [p.reshape(q.shape) for p, q in zip((w @ A).split([q.numel() for q in g.values()]), g.values())]))
    assert alignment(model, losses, w, own) == pytest.approx((1, 1), abs=1e-6)


BASE = ["--target", "sketch", "--eval_every", "10", "--device", "cpu", "--fix_sampling", "--probe_holdout", "0.2", "--probe_size", "32", "--denominator", "neg",
        "--lam", "1.0", "--floor", "0", "--oracle_split"]


def go(feats, out, *extra, steps=20):  # noqa: F811
    a = T.get_args([*BASE, "--steps", str(steps), "--features", feats, "--out_dir", str(out), *extra])
    T.train(a)
    return json.load(open(os.path.join(T.run_dir(a), "result.json")))


def test_logging_does_not_change_training(feats, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setattr(T, "ALIGN_AT", (0, 5))
    monkeypatch.setattr(T, "ALIGN_STEPS", 3)
    for on in ("pairs", "examples"):
        for m in (["--method", "tgp"], ["--method", "oracle"], ["--method", "oracle", "--oracle_mix", "0"]):
            tag = on + "".join(m)
            a, b = (go(feats, tmp_path / (tag + str(i)), "--weight_on", on, *m, *x) for i, x in enumerate(([], ["--log_alignment"])))
            assert same(a["history"], b["history"]) and [s for s, _, _ in b["alignment"]] == [0, 1, 2, 5, 6, 7]
            assert all(abs(c) <= r + 1e-6 and r <= 1 + 1e-6 for _, c, r in b["alignment"])
            if m[-1] != "0":
                assert min(c for _, c, _ in b["alignment"]) > 0


def test_examples_weight_exactly_the_two_pair_domains(feats, tmp_path, monkeypatch):  # noqa: F811
    """Same batches and judges as the pair version; the extra loss is the weighted CE of the first 64 images."""
    seen = {}
    for on in ("pairs", "examples"):
        got = seen[on] = {"batch": [], "judge": [], "w": []}
        real_s, real_p, real_w = T.FeatureBank.sample, T.probe_gradient, T.bounded_weights

        def sample(self, d, n, gen, exclude=None, pool=None):
            r = real_s(self, d, n, gen, exclude, pool)
            got["judge" if pool is not None else "batch"].append(r[0])
            return r

        def weights(u, floor, clip):
            got["w"].append((len(u), floor, clip))
            return real_w(u, floor, clip)
        monkeypatch.setattr(T.FeatureBank, "sample", sample)
        monkeypatch.setattr(T, "bounded_weights", weights)
        go(feats, tmp_path / on, "--method", "tgp", "--weight_on", on)
        monkeypatch.undo()
    for k in ("batch", "judge"):
        assert len(seen["pairs"][k]) and all(torch.equal(a, b) for a, b in zip(seen["pairs"][k], seen["examples"][k]))
    assert set(seen["examples"]["w"]) == {(64, 0.0, 3.0)} and {w[1:] for w in seen["pairs"]["w"]} == {(0.0, 3.0)}


def test_run_list_changes_only_what_is_weighted():
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
    import run_weight_on as R
    for d in R.DATA:
        jobs = [vars(j) for j in R.build(d, "r")]
        assert len(jobs) == len({(j["out_dir"], j["target"], j["seed"]) for j in jobs}) == 160
        pairs, examples = ({(os.path.basename(j["out_dir"]).split("__")[1], j["target"], j["seed"]): j for j in jobs if j["weight_on"] == k} for k in R.KINDS)
        assert pairs.keys() == examples.keys() and all({k for k in p if p[k] != examples[c][k]} == {"weight_on", "out_dir"} for c, p in pairs.items())
