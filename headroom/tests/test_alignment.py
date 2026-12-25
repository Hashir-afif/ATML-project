"""Cosine and reach on the preference data against explicit least squares; watching never changes training."""
import torch

from headroom import alignment, core
from headroom.core import Run
from headroom.tests.test_headroom import fake_bank


def test_measure_and_watch():
    bank = fake_bank(dim=40)
    runs = [Run(m, 1, 0.1, q=q, data_seed=1, train_seed=2) for m in ("perfect", "random", "judge_transfer") for q in (0.0, 0.4)]
    seen = []

    def watch(t, judged, w, res, d, G):
        assert judged == [0, 1, 4, 5]
        cos, reach = alignment.measure(w, res, d, G)
        for i in range(len(judged)):
            A = (res[i][:, None] * d[i]).double()
            c, g = G[i].double(), w[i].double() @ A
            fit = A.T @ torch.linalg.lstsq(A.T, c[:, None], driver="gelsd").solution
            assert abs(cos[i] - g @ c / g.norm() / c.norm()) < 1e-9 and abs(reach[i] - fit.norm() / c.norm()) < 1e-5
            assert cos[i] <= reach[i] + 1e-6 <= 1 + 1e-5
        seen.append(t)
    a = core.train(bank, runs, steps=20, batch=16, watch=watch)[0]
    assert len(seen) == 20 and torch.equal(a, core.train(bank, runs, steps=20, batch=16)[0])
