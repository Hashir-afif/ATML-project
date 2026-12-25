"""Judge labels: the flips reach only the judge, and the learning-rate grid is extended only while that helps."""
import numpy as np
import torch

from headroom import core, judge_labels
from headroom.core import Run
from headroom.tests.test_headroom import fake_bank


def fit(bank, *runs):
    return core.train(bank, list(runs), steps=60, batch=32)[0]


def test_flips_reach_only_the_judge():
    bank = fake_bank()
    kw = dict(target=1, lr=0.1, data_seed=1, train_seed=2)
    same = fit(bank, Run("judge_transfer", q=0.4, **kw), Run("judge_transfer", q=0.4, judge_q=0.4, **kw))
    assert torch.equal(same[0], same[1])
    for m in ("random", "uniform", "all"):
        a, b = fit(bank, Run(m, q=0.0, **kw), Run(m, q=0.0, judge_q=0.4, **kw))
        assert torch.equal(a, b)
    for m in ("judge_transfer", "judge_only"):
        a, b = fit(bank, Run(m, q=0.0, judge_q=0.0, **kw), Run(m, q=0.0, judge_q=0.4, **kw))
        assert not torch.equal(a, b)
    # judge_only ignores the training labels and trains on the reserved pairs
    a, b = fit(bank, Run("judge_only", q=0.0, judge_q=0.2, **kw), Run("judge_only", q=0.4, judge_q=0.2, **kw))
    assert torch.equal(a, b)
    r = Run("judge_only", q=0.0, **kw)
    assert all(np.array_equal(x, bank.judge_split(d, "train", 1)[1]) for x, d in zip(core.pool_lists(bank, r), core.sources_of(bank, r)))


def test_judge_only_is_plain_training_on_the_judge():
    bank = fake_bank()
    run = Run("judge_only", target=1, lr=0.1, q=0.0, judge_q=0.4, data_seed=1, train_seed=2)
    s, sign = bank.inv_sigma(core.sources_of(bank, run), "train"), bank.signs(0.4, 1).float()
    pools, (u, _) = core.pool_lists(bank, run), bank.draws(2, 60, 32)
    w = torch.zeros(bank.X.shape[1])
    for t in range(60):
        rows = [int(pools[(b + t) % 3][min(int(u[t, b] * len(pools[(b + t) % 3])), len(pools[(b + t) % 3]) - 1)]) for b in range(32)]
        v = w.clone().requires_grad_(True)
        d = bank.X[rows] * s * sign[rows][:, None]
        g = torch.autograd.grad(-torch.nn.functional.logsigmoid(d @ v).mean(), v)[0]
        w = w - 0.1 * (1 - t / 60) * (g + core.WEIGHT_DECAY * w)
    assert torch.allclose(fit(bank, run)[0], w * s, atol=1e-4)


def test_grid_is_extended_only_while_it_helps():
    peak = {"middle": 0.03, "low": 1e-4, "very low": 1e-9, "high": 10.0, "flat below 0.01": None}

    def chunks(bank, runs, steps, size):
        yield from ((r, torch.tensor([r[1]]), 0) for r in runs)

    def score(bank, r, w):
        k, lr = r
        return -max(lr, 0.01) if peak[k] is None else -abs(np.log(lr / peak[k]))
    got = judge_labels.tune(None, {k: (lambda lr, k=k: (k, lr)) for k in peak}, 1, 1, score, chunks)
    assert {k: (v[1], v[-1]) for k, v in got.items()} == {"middle": (0.03, False), "low": (1e-4, False), "very low": (1e-5, True),
                                                         "high": (10.0, False), "flat below 0.01": (0.01, False)}


def test_run_list():
    c = judge_labels.cells()
    assert len(c) == len(set(c)) == 18
