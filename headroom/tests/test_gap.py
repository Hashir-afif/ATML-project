"""Gap check: same training as the older code where both exist, tgp_fixed against a slow direct version, and no leaks between the sets."""
import numpy as np
import torch

from headroom import core, gap as G
from headroom.core import Bank, Run
from headroom.tests.test_more_judges import blob


def bank(b, judges=True):
    k = np.arange(len(b["split"])) if judges else np.flatnonzero(np.asarray(b["split"]) != "judge")
    return Bank(b["features"], b["chosen"][k], b["rejected"][k], [b["domain"][i] for i in k], np.asarray(b["split"])[k], np.asarray(b["group"])[k], np.asarray(b["ratio"])[k], "shp")


def test_same_as_the_older_trainer():
    b = blob()
    D, old = G.Data(bank(b), None), bank(b, False)
    names = {"source_only": "uniform", "random": "random", "target_only": "target_only", "tgp_original": "judge_transfer"}
    cells = ((0, 0.1, 0), (3, 0.5, 2))
    runs = [G.GRun(m, tuple(d for d in range(6) if d != t), t, lr, s) for m in names for t, lr, s in cells]
    W, empty = G.train(D, runs, 60, 32)
    V, skipped = core.train(old, [Run(names[r.method], r.target, r.lr, data_seed=r.seed, train_seed=r.seed) for r in runs], 60, 32)
    assert torch.allclose(W, V, rtol=1e-4, atol=1e-6) and torch.equal(empty, skipped)


def test_fixed_and_unseen_against_a_slow_version(monkeypatch):
    monkeypatch.setattr(G, "PER_JUDGE", 20), monkeypatch.setattr(G, "REFRESH", 3), monkeypatch.setattr(G, "N_HESSIAN", 50)
    D = G.Data(bank(blob()), None)
    X, steps, batch, seed = D.bank.X.double(), 7, 16, 1
    for method in ("tgp_unseen", "tgp_fixed", "random_soft", "all_plus_judges", "half_target"):
        r = G.GRun(method, (4,), 2, 0.3, seed)
        got = G.train(D, [G.GRun("source_only", (0, 1, 3), 2, 0.1, 0), r], steps, batch)[0][1].double()
        s, own = D.bank.inv_sigma([4], "train").double(), D.train(4, seed)
        extra = np.concatenate([D.unseen(d, seed) for d in D.judges]) if method == "all_plus_judges" else D.half(2, False) if method == "half_target" else []
        n = 0 if not len(extra) else batch // 2 if method == "half_target" else round(batch * len(extra) / (len(extra) + len(own)))
        u, z = D.bank.draws(seed, steps, batch)
        w = torch.zeros(X.shape[1], dtype=torch.double)
        hess = G.data.rng_for("gap-hessian", D.names[4], seed).choice(own, 50, replace=False)

        def loss(w, rows):
            return torch.nn.functional.softplus(-(X[rows] * s) @ w).mean()

        def g(rows, w=None):
            v = w.clone().requires_grad_()
            return torch.autograd.grad(loss(v, rows), v)[0]
        for t in range(steps):
            rows = [int((extra if i < n else own)[min(int(u[t, i] * len(extra if i < n else own)), len(extra if i < n else own) - 1)]) for i in range(batch)]
            each = torch.stack([g([i], w) for i in rows])
            if t % 3 == 0:
                H = torch.autograd.functional.hessian(lambda v: loss(v, hess), w)
                P = torch.linalg.inv(H + 0.1 * H.trace() / len(H) * torch.eye(len(H)))
            c = torch.stack([g(D.unseen(d, seed), w) for d in D.judges]).mean(0)
            score = {"tgp_unseen": lambda: each @ c, "tgp_fixed": lambda: each @ (P @ c)}.get(method, lambda: z[t].double())()
            v = score.clamp_min(0) / score.clamp_min(0).mean()
            v = {"tgp_unseen": v, "all_plus_judges": torch.ones(batch), "half_target": torch.ones(batch)}.get(method, 0.5 + 0.5 * v.clamp_max(3))
            w = w - 0.3 * (1 - t / steps) * ((v[:, None] * each).mean(0) + core.WEIGHT_DECAY * w)
        assert torch.allclose(got, w * s, rtol=1e-3, atol=1e-5), method


def test_sets_do_not_overlap():
    b = blob()
    b["ratio"] = list(np.random.default_rng(0).uniform(1, 4, len(b["ratio"])))
    b["group"] = [g if s != "heldout" else g.rsplit("-", 1)[0] + "-" + str(int(g.rsplit("-", 1)[1]) // 4) for g, s in zip(b["group"], b["split"])]  # 12 pairs per held-out post
    D = G.Data(bank(b), 2.0)
    G.PER_JUDGE, old = 5, G.PER_JUDGE
    try:
        cells = G.shp_cells(D)
        assert len(cells) == 60 and all(len({c[1] for c in cells if c[0] == "narrow" and c[2] == t}) == 5 for t in D.targets)
        for setting, src, t, s in cells:
            test, a = D.half(t, True), D.half(t, False)
            used = np.concatenate([D.train(d, s) for d in src] + [D.reserved(d, s) for d in src] + [D.unseen(d, s) for d in D.judges] + [D.validation(d) for d in src])
            assert t not in src and not set(test) & set(a) and not set(used) & (set(test) | set(a))
            assert not set(D.bank.group[test]) & set(D.bank.group[a])
            for d in src:
                assert not set(D.bank.group[D.train(d, s)]) & set(D.bank.group[D.reserved(d, s)]) and not set(D.train(d, s)) & set(D.validation(d))
            for rows in (test, a, used):
                assert (D.bank.ratio[rows] >= 2).all()
                assert max(np.unique(D.bank.group[rows], return_counts=True)[1]) <= 5
    finally:
        G.PER_JUDGE = old
