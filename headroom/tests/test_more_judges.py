"""Job C: the trainer against the older one and against explicit gradients, the judge sets, tuning without target data, resume and summary."""
import json
import os

import numpy as np
import pytest
import torch

from headroom import core, more_judges as J
from headroom.core import Bank, Run
from headroom.judge_labels import tune


def blob(seed=0, per=150, dim=10, n_judge=24):
    """6 targets with train and held-out pairs, 8 judge domains with n_judge pairs each."""
    r = np.random.default_rng(seed)
    dom, split, group = [], [], []
    for d in range(6):
        for sp, n in (("train", per), ("heldout", 40)):
            for i in range(n):
                dom.append(f"t{d}"), split.append(sp), group.append(f"{d}-{sp}-{i // 3}")
    for d in range(8):
        for i in range(n_judge):
            dom.append(f"j{d}"), split.append("judge"), group.append(f"j{d}-{i // 3}")
    n = len(dom)
    f = torch.tensor(r.normal(size=(2 * n, dim)) * np.linspace(0.5, 3, dim), dtype=torch.float32)
    a, b = np.arange(n), np.arange(n, 2 * n)
    better = (f[a] - f[b]).numpy() @ r.normal(size=dim) + r.normal(size=n) > 0
    return {"features": f, "chosen": torch.tensor(np.where(better, a, b)), "rejected": torch.tensor(np.where(better, b, a)), "domain": dom, "split": split,
            "group": group, "ratio": [2.0] * n, "n_judge": n_judge}


def old_bank(b):
    k = np.flatnonzero(np.asarray(b["split"]) != "judge")
    return Bank(b["features"], b["chosen"][k], b["rejected"][k], [b["domain"][i] for i in k], np.asarray(b["split"])[k], np.asarray(b["group"])[k], np.asarray(b["ratio"])[k], "shp")


def test_same_as_the_older_trainer(monkeypatch):
    b = blob()
    D, old = J.Data(b, "cpu"), old_bank(b)
    monkeypatch.setattr(D, "judge", lambda m, t, s: [D.bank.judge_split(d, "train", s)[1] for d in D.sources(t)])
    runs = [J.JRun(m, t, lr, s) for m in ("all", "random", "tgp_trained") for t, lr, s in ((0, 0.1, 0), (3, 0.5, 2))]
    names = {"all": "uniform", "random": "random", "tgp_trained": "judge_mixed"}
    W, skipped, agree = J.train(D, runs, 60, 32, check_at=(5, 30))
    V, skip_old = core.train(old, [Run(names[r.method], r.target, r.lr, data_seed=r.seed, train_seed=r.seed) for r in runs], 60, 32)
    assert torch.allclose(W, V, rtol=1e-4, atol=1e-6) and torch.equal(skipped, skip_old)
    assert agree[:4].isnan().all() and not agree[4:].isnan().any()
    assert torch.allclose(W, J.train(D, runs, 60, 32)[0], rtol=1e-6)  # logging changes nothing
    for r in runs:
        assert np.array_equal(D.bank.target_rows(r.target, "train", True), old.target_rows(r.target, "train", True))


def test_one_step_against_explicit_gradients(monkeypatch):
    """Scores, agreement and the update of one TGP step, with autograd on every pair."""
    D = J.Data(blob(), "cpu")
    b, run = D.bank, J.JRun("tgp_unseen_4", 2, 0.3, 1)
    s = b.inv_sigma(D.sources(2), "train")
    u, _ = b.draws(1, 3, 32)
    pools = [b.judge_split(d, "train", 1)[0] for d in D.sources(2)]
    w, seen = torch.zeros(b.X.shape[1]), []

    def grad(row):
        v = w.clone().requires_grad_(True)
        return torch.autograd.grad(-torch.nn.functional.logsigmoid((v * s) @ b.X[int(row)]), v)[0]
    for t in range(3):
        rows = [pools[(i + t) % 5][int(u[t, i] * len(pools[(i + t) % 5]))] for i in range(32)]
        g = torch.stack([grad(i) for i in rows])
        c = torch.stack([torch.stack([grad(i) for i in l]).mean(0) for l in D.judge(run.method, 2, 1)]).mean(0)
        c_true = torch.stack([grad(i) for i in b.target_rows(2, "train", False)]).mean(0)
        from scipy.stats import spearmanr
        seen.append(spearmanr(g @ c, g @ c_true).statistic)
        p = (g @ c).clamp_min(0)
        w = w - 0.3 * (1 - t / 3) * (((p / p.mean())[:, None] * g).mean(0) + core.WEIGHT_DECAY * w)
    monkeypatch.setattr(J, "CHECK_STEPS", 3)
    W, _, agree = J.train(D, [run, J.JRun("random", 0, 0.1, 0)], 3, 32, check_at=(0,))
    assert torch.allclose(W[0], w * s, rtol=1e-4, atol=1e-6) and agree[0, 0].item() == pytest.approx(np.mean(seen), abs=1e-4)


def test_judge_sets():
    D = J.Data(blob(), "cpu")
    dom, orders = D.bank.dom, set()
    for s in range(5):
        orders.add(tuple(D.order(s)))
        before = []
        for k in J.KS:
            lists = D.judge(f"tgp_unseen_{k}", 0, s)
            who = [int(dom[l[0]]) for l in lists]
            assert len(who) == k and who[:len(before)] == before and sum(map(len, lists)) == D.n == 24
            assert all(len(set(dom[l])) == 1 and D.is_judge[l].all() for l in lists)
            assert all(np.array_equal(x, y) for x, y in zip(lists, D.judge(f"all_plus_{k}", 3, s)))  # the same pairs, whatever the target
            before = who
        t = D.judge("tgp_trained", 1, s)
        assert sum(map(len, t)) == D.n and {int(dom[l[0]]) for l in t} == set(D.sources(1)) and max(map(len, t)) - min(map(len, t)) <= 1
        train = set(np.concatenate([D.bank.judge_split(d, "train", s)[0] for d in D.sources(1)]))
        assert not train & set(np.concatenate(t))
        assert not set(D.bank.group[list(train)]) & set(D.bank.group[np.concatenate(t)])
    assert len(orders) == 5


def test_plain_training_uses_the_judge_pairs_in_proportion(monkeypatch):
    D = J.Data(blob(), "cpu")
    used = []
    X = D.bank.X

    class Spy:
        shape = X.shape

        def __getitem__(self, i):
            used.append(i)
            return X[i]
    D.bank.inv_sigma(D.sources(0), "train")
    monkeypatch.setattr(D.bank, "X", Spy())
    J.train(D, [J.JRun("all_plus_2", 0, 0.1, 0), J.JRun("all", 0, 0.1, 0)], 40, 64)
    rows = torch.stack(used).numpy()
    n_src = sum(len(D.bank.judge_split(d, "train", 0)[0]) for d in D.sources(0))
    assert set(D.is_judge[rows[:, 0]].sum(1)) == {round(64 * 24 / (24 + n_src))} and not D.is_judge[rows[:, 1]].any()
    assert set(D.bank.dom[rows[:, 1]].ravel()) == set(D.sources(0))


def test_tuning_never_sees_the_target_or_a_judge():
    b = blob()
    D = J.Data(b, "cpu")
    w = torch.randn(D.bank.X.shape[1])
    v = J.source_accuracy(D, 2, w)
    bad = (D.bank.dom == 2) | D.is_judge | (D.bank.split == "train")
    D.bank.X[torch.from_numpy(bad)] = float("nan")
    assert J.source_accuracy(D, 2, w) == v


def test_run_resume_and_summary(tmp_path, capsys):
    b = blob()
    torch.save(b, tmp_path / "x.pt")
    out = str(tmp_path / "o")
    J.run(str(tmp_path / "x.pt"), out, "cpu", "0/2", 20, 80, float("inf"), parts=4)
    assert len(os.listdir(out)) == 2
    first = {p: os.path.getmtime(os.path.join(out, p)) for p in os.listdir(out)}
    J.run(str(tmp_path / "x.pt"), out, "cpu", "0/1", 20, 80, float("inf"), parts=4)
    assert len(os.listdir(out)) == 4 and all(os.path.getmtime(os.path.join(out, p)) == m for p, m in first.items())
    r = json.load(open(os.path.join(out, "seed0_t0.json")))
    assert list(r["methods"]) == J.METHODS and r["repeat_difference"] < 1e-3
    capsys.readouterr()
    J.summary(out)
    text = capsys.readouterr().out
    assert "4 of 30 parts, 44 of 330" in text and "VERDICT: incomplete" in text and "MAIN COMPARISONS" in text
    J.summary(str(tmp_path / "none"))
