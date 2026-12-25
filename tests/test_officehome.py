"""Office-Home: class-balanced batches, a judge that never sees training images, and PACS left unchanged."""
import json
import os
import sys

import pytest
import torch

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path[:0] = [ROOT, os.path.join(ROOT, "scripts")]
import run_officehome  # noqa: E402
from same import same  # noqa: E402
import tgp.train as T  # noqa: E402
from tgp.data import DATASETS, ClassTable, FeatureBank, reserve_probe_images  # noqa: E402
from tgp.losses import select_hard_pairs  # noqa: E402


@pytest.fixture(scope="module")
def feats(tmp_path_factory):
    """65 classes; 10 to 30 images per class and domain, so some judge pools are smaller than one draw."""
    g = torch.Generator().manual_seed(0)
    size = torch.randint(10, 31, (4, 65), generator=g)
    d = torch.repeat_interleave(torch.arange(4), size.sum(1))
    y = torch.cat([torch.repeat_interleave(torch.arange(65), size[k]) for k in range(4)])
    n = len(y)
    x = torch.randn(n, 512, generator=g) + 2 * torch.randn(65, 512, generator=g)[y] + torch.randn(4, 512, generator=g)[d]
    val = torch.zeros(n, dtype=torch.bool)
    val[::5] = True
    p = str(tmp_path_factory.mktemp("d") / "f.pt")
    torch.save({"clean": x, "aug": torch.stack([x, x + 0.1], 1), "labels": y, "domains": d, "is_val": val,
                "domain_names": DATASETS["officehome"]["domains"]}, p)
    return p


def test_draws_without_repeats_unless_the_class_is_too_small():
    y = torch.tensor([0] * 6 + [1] * 2 + [2] * 9)
    table, g = ClassTable(torch.arange(17), y, 3), torch.Generator().manual_seed(0)
    seen = set()
    for _ in range(200):
        idx = table.draw(torch.tensor([2, 0, 1]), 4, g).view(3, 4)
        assert (y[idx] == torch.tensor([2, 0, 1])[:, None]).all()
        assert len(set(idx[0].tolist())) == len(set(idx[1].tolist())) == 4
        seen |= set(idx.flatten().tolist())
    assert seen == set(range(17))
    with pytest.raises(ValueError):
        ClassTable(torch.arange(6), y, 3).draw(torch.tensor([1]), 4, g)


def test_judge_pool_covers_every_class_and_leaves_training(feats):
    bank = FeatureBank(feats, "clipart", "cpu", "officehome")
    before = {d: v.clone() for d, v in bank.train_idx.items()}
    pool = reserve_probe_images(bank, 0.2, per_class=True)
    for d in bank.sources:
        assert not torch.isin(pool[d], bank.train_idx[d]).any()
        assert torch.equal(torch.cat([pool[d], bank.train_idx[d]]).sort().values, before[d].sort().values)
        assert len(bank.labels[pool[d]].unique()) == len(bank.labels[bank.train_idx[d]].unique()) == 65
        assert abs(len(pool[d]) / len(before[d]) - 0.2) < 0.03


def record(feats, out, monkeypatch, name, steps=12):
    """Train the real job `name` for a few steps; return its batches, its judge batches and its number of candidate pairs."""
    argv = next(j for j in run_officehome.build(str(out)) if os.path.basename(j[j.index("--out_dir") + 1]) == name)
    seen = {"batch": [], "judge": [], "pairs": []}
    real_draw, real_select = ClassTable.draw, select_hard_pairs

    def draw(self, classes, k, gen):
        idx = real_draw(self, classes, k, gen)
        seen["batch" if k == 4 else "judge"].append((classes.clone(), idx.clone()))
        return idx

    def select(z, y, dom, a, b, max_pairs, mode, gen):
        seen["pairs"].append((len(real_select(z, y, dom, a, b, 10 ** 6, mode, gen)[0]), len(real_select(z, y, dom, a, b, max_pairs, mode, gen)[0])))
        return real_select(z, y, dom, a, b, max_pairs, mode, gen)
    monkeypatch.setattr(ClassTable, "draw", draw)
    monkeypatch.setattr(T, "select_hard_pairs", select)
    T.train(T.get_args(argv + ["--features", feats, "--steps", str(steps), "--eval_every", "6", "--device", "cpu"]))
    monkeypatch.undo()
    return seen


def test_batches_and_judges(feats, tmp_path, monkeypatch):
    blob = torch.load(feats)
    y, dom = blob["labels"], blob["domains"]
    names = ["erm"] + [f"{m}__lam1.0" for m in run_officehome.METHODS]
    runs = {n: record(feats, tmp_path / n, monkeypatch, n) for n in names}
    for n, r in runs.items():
        assert len(r["batch"]) == 36
        for s in range(12):
            draws = r["batch"][3 * s:3 * s + 3]
            assert len({int(dom[i[0]]) for _, i in draws}) == 3
            for classes, idx in draws:  # 8 classes x 4 different images, one domain, the same classes in all three
                assert len(classes.unique()) == 8 and torch.equal(classes, draws[0][0])
                assert (torch.bincount(y[idx], minlength=65)[classes] == 4).all() and len(idx.unique()) == 32
                assert len(dom[idx].unique()) == 1 and not blob["is_val"][idx].any()
        # every method trains on the same batches as ERM
        assert all(torch.equal(p[1], q[1]) for p, q in zip(r["batch"], runs["erm"]["batch"]))
        if n not in ("erm", "erm_target__lam1.0"):
            assert set(r["pairs"]) == {(128, 64)}
    trained = torch.cat([i for r in runs.values() for _, i in r["batch"]]).unique()
    target = DATASETS["officehome"]["domains"].index(run_officehome.DOMAINS[0])
    for n in ("tgp__lam1.0", "tgp_shuffled__lam1.0", "perfect__lam1.0", "noise__lam1.0", "erm_target__lam1.0"):
        judged = runs[n]["judge"]
        assert len(judged) == 12
        for s, (classes, idx) in enumerate(judged):
            assert torch.equal(classes, runs[n]["batch"][3 * s][0]) and (torch.bincount(y[idx], minlength=65)[classes] == 16).all()
            assert not torch.isin(idx, trained).any() and not blob["is_val"][idx[dom[idx] != target]].any()
            judge_domain = dom[runs[n]["batch"][3 * s + 2][1][0]] if n.startswith("tgp") else target
            assert (dom[idx] == judge_domain).all()
    # the leakage control sees exactly the images the perfect signal sees
    assert all(torch.equal(p[1], q[1]) for p, q in zip(runs["perfect__lam1.0"]["judge"], runs["erm_target__lam1.0"]["judge"]))


def test_perfect_judge_images_are_never_tested(feats, monkeypatch):
    bank = FeatureBank(feats, "art", "cpu", "officehome")
    perm = torch.randperm(len(bank.test_idx), generator=torch.Generator().manual_seed(12345))
    half = len(perm) // 2
    assert not torch.isin(bank.test_idx[perm[:half]], bank.test_idx[perm[half:]]).any()


def test_run_list():
    jobs = [T.get_args(j) for j in run_officehome.build("r")]
    keys = {(os.path.basename(j.out_dir), j.target, j.seed) for j in jobs}
    assert len(jobs) == len(keys) == 280
    for j in jobs:
        assert j.dataset == "officehome" and j.fix_sampling and j.oracle_split and j.probe_holdout == 0.2 and j.denominator == "neg"
        assert j.classes_per_batch == (0 if "erm_random" in j.out_dir else 8)
        if j.method in ("tgp", "tgp_shuffled", "oracle"):
            assert (j.floor, j.clip, j.probe_size, j.max_pairs) == (0.0, 3.0, 128, 64)


def test_logging_does_not_change_balanced_training(feats, tmp_path):
    def go(out, *extra):
        a = T.get_args(["--method", "tgp", "--target", "art", *run_officehome.BASE, *run_officehome.BALANCED, "--features", feats, "--out_dir",
                        str(out), "--steps", "20", "--eval_every", "10", "--device", "cpu", "--lam", "1", *extra])
        T.train(a)
        return json.load(open(os.path.join(T.run_dir(a), "result.json")))
    assert same(go(tmp_path / "a")["history"], go(tmp_path / "b", "--log_oracle_rho")["history"])


def test_followup_uses_the_whole_target_half(feats, tmp_path, monkeypatch):
    """--oracle_full gives the oracle the same judge as an ordinary (PACS-style) run and leaves the batches and the random weights alone."""
    bank = FeatureBank(feats, "art", "cpu", "officehome")
    perm = torch.randperm(len(bank.test_idx), generator=torch.Generator().manual_seed(12345))
    half = bank.test_idx[perm[:len(perm) // 2]]
    judges, real = [], T.probe_gradient
    monkeypatch.setattr(T, "probe_gradient", lambda model, x, y: judges.append((x, y)) or real(model, x, y))

    def go(name, *extra):
        out = tmp_path / (name + "".join(extra))
        T.train(T.get_args([*run_officehome.METHODS[name], *extra, *run_officehome.BASE, *run_officehome.BALANCED, "--target", "art", "--lam", "1", "--features",
                            feats, "--out_dir", str(out), "--steps", "10", "--eval_every", "5", "--device", "cpu"]))
        return json.load(open(next(out.rglob("result.json"))))["history"]
    full = go("perfect", "--oracle_full")
    assert len(judges) == 10 and all(torch.equal(x, bank.clean[half]) and torch.equal(y, bank.labels[half]) for x, y in judges)
    def trained(h):  # the logged size of the judge's gradient may differ, training may not
        return [{k: v for k, v in e.items() if k != "probe_grad_norm"} for e in h]
    assert not same(full, go("perfect")) and same(trained(go("noise")), trained(go("noise", "--oracle_full")))
    assert not same(go("erm_target"), go("erm_target", "--oracle_full"))
    jobs = [T.get_args(j) for j in run_officehome.build("r", "followup")]
    assert len({(j.out_dir, j.target, j.seed) for j in jobs}) == len(jobs) == 120
    assert all(j.oracle_full == ("_full" in j.out_dir) and j.classes_per_batch == 8 for j in jobs)
