"""Synthetic checks: python -m pytest headroom/tests -q"""
import numpy as np
import pandas as pd
import pytest
import torch

from headroom import core, data, features
from headroom.core import METHODS, SOURCE_ONLY, Bank, Run


def fake_bank(seed=0, per=120, dim=12, domains=4, flip_target=None):
    """Random preference data with an SHP-like table (train, heldout and band rows)."""
    r = np.random.default_rng(seed)
    dom, split, group, ratio = [], [], [], []
    for d in range(domains):
        for sp, n in (("train", per), ("heldout", per // 3), ("band", per)):
            g0 = {"train": 0, "band": 0, "heldout": 1000}[sp]
            for i in range(n):
                dom.append(f"d{d}"), split.append(sp), group.append(f"{d}-{g0 + i // 3}")
                ratio.append([1.1, 1.5, 3.0][i % 3])
    n = len(dom)
    truth = r.normal(size=dim)
    f = torch.tensor(r.normal(size=(2 * n, dim)) * np.linspace(0.5, 3, dim), dtype=torch.float32)
    a, b = np.arange(n), np.arange(n, 2 * n)
    better = (f[a] - f[b]).numpy() @ truth + r.normal(size=n) > 0
    c, j = np.where(better, a, b), np.where(better, b, a)
    if flip_target is not None:
        t = np.array(dom) == f"d{flip_target}"
        c[t], j[t] = j[t].copy(), c[t].copy()
    return Bank(f, torch.tensor(c), torch.tensor(j), dom, split, group, ratio, name="fake")


def reference(bank, run, steps, batch):
    """Slow, separate implementation of one run with autograd gradients for every pair."""
    s = bank.inv_sigma(core.sources_of(bank, run), run.pool)
    sign = bank.signs(run.q, run.data_seed).float()
    pools, judges = core.pool_lists(bank, run), core.judge_lists(bank, run) if run.method in core.JUDGED else None
    u, z = bank.draws(run.train_seed, steps, batch)
    w = torch.zeros(bank.X.shape[1])

    def pair_grad(row, clean):
        v = w.clone().requires_grad_(True)
        loss = -torch.nn.functional.logsigmoid((v * s) @ bank.X[row] * (1.0 if clean else sign[row]))
        return loss.item(), torch.autograd.grad(loss, v)[0]
    for t in range(steps):
        use, jset = pools, judges
        if run.method == "judge_transfer":
            c = t % len(pools)
            use, jset = pools[:c] + pools[c + 1:], [judges[c]]
        rows = [use[(b + t) % len(use)] for b in range(batch)]
        rows = [int(p[min(int(u[t, b] * len(p)), len(p) - 1)]) for b, p in enumerate(rows)]
        loss, g = zip(*[pair_grad(i, run.method == "target_only") for i in rows])
        g = torch.stack(g)
        if run.method in core.JUDGED:
            G = sum(torch.stack([pair_grad(int(i), run.method == "perfect")[1] for i in p]).mean(0) for p in jset) / len(jset)
            score = g @ G
        if run.method in core.JUDGED or run.method == "random":
            p = (score if run.method in core.JUDGED else z[t]).clamp_min(0)
            wt = p / p.mean() if p.sum() > 0 else p
        elif run.method == "filter":
            k = int(round(core.DROP * batch))
            wt = torch.ones(batch)
            wt[np.argsort(-np.array(loss), kind="stable")[:k].copy()] = 0
            wt = wt / wt.mean()
        else:
            wt = torch.ones(batch)
        w = w - run.lr * (1 - t / steps) * ((wt[:, None] * g).mean(0) + core.WEIGHT_DECAY * w)
    return w * s


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("pool", ["train", "2+"])
def test_batched_training_matches_autograd_reference(method, pool):
    bank = fake_bank()
    run = Run(method, 1, 0.3, q=0.2, data_seed=1, train_seed=2, pool=pool, skip=3 if pool == "train" else None)
    others = [Run(m, t, 0.5, q=0.1, train_seed=5, pool=pool) for m in METHODS for t in (0, 2)]
    W, _ = core.train(bank, others[:5] + [run] + others[5:], steps=6, batch=20)
    torch.testing.assert_close(W[5], reference(bank, run, 6, 20), rtol=1e-3, atol=1e-5)


def test_target_labels_reach_only_the_analysis_methods():
    a, b = fake_bank(), fake_bank(flip_target=1)
    assert not torch.equal(a.X, b.X)
    for method in METHODS:
        run = [Run(method, 1, 0.3, q=0.2)]
        same = torch.equal(core.train(a, run, 20, 32)[0], core.train(b, run, 20, 32)[0])
        assert same == (method in SOURCE_ONLY), method


def test_source_only_methods_never_touch_target_or_skipped_rows():
    bank = fake_bank()
    for method in SOURCE_ONLY:
        run = Run(method, 1, 0.3, skip=2)
        rows = np.concatenate(core.pool_lists(bank, run) + (core.judge_lists(bank, run) if method in core.JUDGED else []))
        assert set(bank.dom[rows]) == {0, 3} and set(bank.split[rows]) == {"train"}


def test_prompts_do_not_cross_splits():
    bank = fake_bank()
    for d in range(4):
        for pool in ("train", "2+"):
            tr, ju = bank.judge_split(d, pool, 3)
            assert not set(bank.group[tr]) & set(bank.group[ju])
            assert abs(len(set(bank.group[ju])) / len(set(bank.group[np.r_[tr, ju]])) - core.JUDGE_SHARE) < 0.03
            a, b = bank.target_rows(d, pool, False), bank.target_rows(d, pool, True)
            assert len(a) and len(b) and not set(bank.group[a]) & set(bank.group[b])


@pytest.mark.parametrize("q", [0.0, 0.1, 0.35, 0.4])
def test_flip_share_is_exact_and_nested(q):
    bank = fake_bank(per=200)
    s = bank.signs(q, 4).numpy()
    for d in range(4):
        rows = bank.train_rows(d, "train")
        assert (s[rows] < 0).mean() == pytest.approx(q, abs=0.5 / len(rows) + 1e-9)
    assert ((s < 0) <= (bank.signs(0.4, 4).numpy() < 0)).all()
    if q:
        assert not np.array_equal(s, bank.signs(q, 5).numpy())


def test_filter_drops_the_highest_loss_30_percent():
    loss = torch.rand(3, core.BATCH)
    ids = torch.full((3,), METHODS.index("filter"))
    w, _ = core.batch_weights(ids, loss, torch.zeros_like(loss), torch.zeros_like(loss))
    assert ((w == 0).sum(1) == round(0.3 * core.BATCH)).all() and torch.allclose(w.mean(1), torch.ones(3))
    for i in range(3):
        assert loss[i][w[i] == 0].min() >= loss[i][w[i] > 0].max()


def test_no_positive_usefulness_skips_the_step():
    ids = torch.tensor([METHODS.index("judge_mixed"), METHODS.index("all")])
    w, none = core.batch_weights(ids, torch.rand(2, 8), -torch.ones(2, 8), torch.zeros(2, 8))
    assert (w[0] == 0).all() and (w[1] == 1).all() and none.tolist() == [True, False]


def test_methods_with_the_same_pool_see_the_same_batches():
    """With lr 0.3 and one step from w = 0, every loss is equal, so 'all' and target-independent draws must agree."""
    bank = fake_bank()
    runs = [Run("all", 1, 0.3, train_seed=7), Run("all", 1, 0.3, train_seed=7, data_seed=9), Run("all", 1, 0.3, train_seed=8)]
    W, _ = core.train(bank, runs, 5, 32)
    assert torch.equal(W[0], W[1]) and not torch.equal(W[0], W[2])


def test_capped_sample_and_leak_check():
    g = ["a"] * 50 + ["b"] * 3 + ["c"]
    keep = data.capped_sample(g, 100, 5, np.random.default_rng(0))
    assert sorted(g[i] for i in keep) == ["a"] * 5 + ["b"] * 3 + ["c"]
    df = pd.DataFrame({"domain": ["x", "x"], "split": ["train", "heldout"], "group": ["p", "p"], "prompt": ["t", "t"]})
    with pytest.raises(AssertionError):
        data.check(df)


def test_hh_parsing():
    t = "\n\nHuman: Hi  there\n\nAssistant: Hello\n\nHuman: Bye\n\nAssistant: See you"
    p, r = data.split_hh(t)
    assert p.endswith("\n\nAssistant:") and r == "See you" and data.first_turn(p) == "hi there"


class FakeTok:
    def __call__(self, text, add_special_tokens):
        return {"input_ids": [ord(c) % 97 + 1 for c in text]}


def test_encode_cuts_the_prompt_start_and_keeps_the_response():
    tok = FakeTok()
    ids, n = features.encode(tok, "abcdefghij", "xyz", max_len=8)
    assert n == 5 and ids[-5:] == tok("\n\nxyz", False)["input_ids"] and ids[:3] == tok("hij", False)["input_ids"]
    ids, n = features.encode(tok, "abc", "y" * 50, max_len=8)
    assert len(ids) == n == 8


def test_embedding_averages_only_response_tokens_and_ignores_padding():
    class M:
        def __call__(self, input_ids, attention_mask):
            h = input_ids[..., None].float()
            return type("O", (), {"last_hidden_state": torch.where(attention_mask[..., None] > 0, h, torch.tensor(1e6))})
    out = features.embed(M(), [[9, 9, 2, 4], [5, 7]], [2, 1], "cpu")
    assert out[:, 0].tolist() == [3.0, 7.0]


def test_batches_cover_every_text_once_within_the_token_limit():
    n = np.random.default_rng(0).integers(1, 512, 500)
    b = features.batches(list(n), max_tokens=4000, max_items=16)
    assert sorted(i for x in b for i in x) == list(range(500))
    assert all(len(x) <= 16 and (len(x) == 1 or len(x) * max(n[x]) <= 4000) for x in b)


def test_tuning_uses_no_target_or_scored_domain_labels(monkeypatch):
    """Flipping every label of domain 1 must not change rates or weights of runs that leave domain 1 out."""
    from headroom import tuned
    monkeypatch.setattr(core, "BATCH", 32)
    a, b = fake_bank(), fake_bank(flip_target=1)
    runs = {(m, skip): (lambda lr, m=m, skip=skip: Run(m, 1, lr, q=0.2, skip=skip)) for m in ("all", "filter", "judge_transfer") for skip in (None, 3)}
    x, y = tuned.tune(a, runs, 20, 50), tuned.tune(b, runs, 20, 50)
    for k in runs:
        assert x[k][0] == y[k][0] and torch.equal(x[k][1], y[k][1])
    swapped = {("all", 1): lambda lr: Run("all", 0, lr, q=0.2, skip=1)}  # the scored domain S = 1 is left out as well
    assert torch.equal(tuned.tune(a, swapped, 20, 50)[("all", 1)][1], tuned.tune(b, swapped, 20, 50)[("all", 1)][1])


def test_tuning_picks_the_best_rate_on_noisy_source_validation():
    from headroom import tuned
    bank = fake_bank()
    run, w, _ = tuned.tune(bank, {0: lambda lr: Run("all", 2, lr, q=0.3)}, 40, 50)[0]
    scores = [tuned.source_val(bank, r, v) for r, v, _ in
              ((r, core.train(bank, [r], 40)[0][0], 0) for r in [Run("all", 2, lr, q=0.3) for lr in tuned.GRID])]
    assert run.lr == tuned.GRID[int(np.argmax(scores))] and tuned.source_val(bank, run, w) == pytest.approx(max(scores), abs=1e-6)
