"""Jobs A and B: the class split of the weights, the run lists, the summaries, and that old options are unchanged."""
import json
import os
import subprocess
import sys

import numpy as np
import pytest
import torch

import tgp.train as T
from same import same
from test_dial import feats  # noqa: F401  (synthetic PACS-like features)
from tgp.losses import reweight_by_class

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import run_dec26 as R  # noqa: E402

BASE = ["--target", "sketch", "--eval_every", "10", "--steps", "20", "--device", "cpu", *R.COMMON, "--lam", "1"]


def go(feats, out, *extra):  # noqa: F811
    a = T.get_args([*BASE, "--features", feats, "--out_dir", str(out), *extra])
    T.train(a)
    return json.load(open(os.path.join(T.run_dir(a), "result.json"))), out


def by_hand(w, c, how, prior=None):
    out = []
    for i in range(len(w)):
        mean = np.mean([w[j] for j in range(len(w)) if c[j] == c[i]])
        out.append({"class_only": mean, "within_class": w[i] / mean if mean > 0 else 1.0}.get(how) if prior is None else prior[c[i]])
    return np.array(out) / (np.mean(out) if prior is not None else 1)


@pytest.mark.parametrize("how", ["class_only", "within_class", "class_prior"])
def test_class_split_of_the_weights(how):
    g = torch.Generator().manual_seed(0)
    for _ in range(20):
        c = torch.randint(0, 6, (64,), generator=g)  # class 6 is absent
        w = torch.rand(64, generator=g).double() * (torch.rand(64, generator=g) < 0.5)
        w[c == 2] = 0  # a class the judge rejects completely
        w = w / w.mean()
        prior = torch.rand(7, generator=g).double()
        v = reweight_by_class(w, c, how, 7, prior)
        assert np.allclose(v.numpy(), by_hand(w.tolist(), c.tolist(), how, prior.tolist() if how == "class_prior" else None))
        assert abs(v.mean() - 1) < 1e-9
        for k in c.unique():
            if how == "within_class":
                assert abs(v[c == k].mean() - 1) < 1e-9
            else:
                assert v[c == k].max() - v[c == k].min() < 1e-12
        if how == "within_class":
            assert (v[c == 2] == 1).all()


def test_weights_and_prior_inside_training(feats, tmp_path, monkeypatch):  # noqa: F811
    """The weights that reach the loss, for pairs and examples; the prior uses only the labelled half and the source training images."""
    for on in R.KINDS:
        z = {n: np.load(os.path.join(T.run_dir(T.get_args([*BASE, "--features", feats, "--out_dir", str(go(feats, tmp_path / (on + n), *f, "--weight_on", on)[1]), *f])), "diag.npz"))
             for n, f in R.WEIGHTS.items()}
        for n, d in z.items():
            for s in np.unique(d["step"]):
                w, c = d["weight"][d["step"] == s], d["cls"][d["step"] == s]
                assert abs(w.mean() - 1) < 1e-5
                if n in ("class_only", "class_prior"):
                    assert all(np.ptp(w[c == k]) < 1e-5 for k in np.unique(c))
                if n == "within_class":
                    assert all(abs(w[c == k].mean() - 1) < 1e-5 for k in np.unique(c))
        first = [z[n]["cls"][z[n]["step"] == 0] for n in z]  # same batch, same items
        assert all(np.array_equal(first[0], f) for f in first)
        p, o = (z[n]["weight"][z[n]["step"] == 0] for n in ("perfect", "class_only"))
        assert np.allclose(o, by_hand(p, first[0], "class_only"), atol=1e-5)
    seen = []
    real = T.reweight_by_class
    monkeypatch.setattr(T, "reweight_by_class", lambda w, c, how, n, prior=None: seen.append(prior) or real(w, c, how, n, prior))
    go(feats, tmp_path / "prior", "--method", "erm", "--reweight", "class_prior")
    blob = torch.load(feats)
    y, d, val = blob["labels"], blob["domains"], blob["is_val"]
    test = torch.where(d == 3)[0]
    half = test[torch.randperm(len(test), generator=torch.Generator().manual_seed(12345))[:len(test) // 2]]
    src = []
    for k in range(3):
        idx = torch.where((d == k) & ~val)[0]
        idx = idx[torch.randperm(len(idx), generator=torch.Generator().manual_seed(12345 + k))[int(round(0.2 * len(idx))):]]
        src.append(torch.bincount(y[idx], minlength=7) / len(idx))
    assert torch.allclose(seen[0], torch.bincount(y[half], minlength=7) / len(half) / torch.stack(src).mean(0))


def test_old_options_are_unchanged_and_accuracy_per_class_adds_up(feats, tmp_path):  # noqa: F811
    """Against the last commit before this change."""
    old = tmp_path / "old"
    old.mkdir()
    tar = subprocess.run(["git", "archive", "a8c6994", "tgp"], cwd=ROOT, capture_output=True)
    if tar.returncode:
        pytest.skip("needs the git history")
    subprocess.run(["tar", "-x", "-C", str(old).replace("\\", "/"), "-f", "-"] if os.name != "nt" else ["tar", "-xf", "-", "-C", str(old)], input=tar.stdout, check=True)
    for i, f in enumerate((["--method", "erm"], ["--method", "tgp"], ["--method", "oracle"], ["--method", "oracle", "--oracle_mix", "0", "--weight_on", "examples"],
                           ["--method", "erm_target"], ["--method", "supcon"])):
        new, _ = go(feats, tmp_path / f"n{i}", *f)
        cmd = [sys.executable, "-m", "tgp.train", *BASE, "--features", feats, "--out_dir", str(tmp_path / f"o{i}"), *f]
        subprocess.run(cmd, cwd=old, check=True, capture_output=True, env=dict(os.environ, OMP_NUM_THREADS=str(torch.get_num_threads())))
        before = json.load(open(os.path.join(T.run_dir(T.get_args([*BASE, "--out_dir", str(tmp_path / f"o{i}"), *f])), "result.json")))
        assert same(new["history"], before["history"]), f
        c = new["test_by_class_at_best_val"]
        assert sum(c["correct"]) / sum(c["images"]) == pytest.approx(new["test_at_best_val"])


def test_wrong_uses_are_refused(feats, tmp_path):  # noqa: F811
    for f in (["--method", "tgp", "--reweight", "class_only"], ["--method", "erm", "--reweight", "class_only"], ["--method", "oracle", "--oracle_mix", "0", "--reweight", "within_class"]):
        with pytest.raises(ValueError):
            go(feats, tmp_path / "x", *f)


def test_run_lists():
    for job, n in (("A", 240), ("B", 200)):
        jobs = R.build(job, "r")
        assert len({T.run_dir(j) for j in jobs}) == len(jobs) == n
        assert sorted(T.run_dir(j) for k in (0, 1) for j in jobs[k::2]) == sorted(T.run_dir(j) for j in jobs)
        for j in jobs:
            assert (j.oracle_split, j.fix_sampling, j.probe_holdout, j.floor, j.clip, j.steps, j.denominator, j.oracle_probe) == (True, True, 0.2, 0, 3, 3000, "neg", 0)
            assert (j.classes_per_batch, j.oracle_full) == ((0, False) if j.dataset == "pacs" else (8, True))
    a, b = (R.build(j, "r") for j in "AB")
    assert {j.lam for j in a} == {1.0} and {(j.method, j.lam) for j in b} == {("oracle", 3.0), ("oracle", 10.0), ("erm_target", 1.0)} and {j.weight_on for j in b if j.method == "oracle"} == {"examples"}


def fake(base, job, value):
    for j in R.build(job, base):
        os.makedirs(T.run_dir(j), exist_ok=True)
        acc = value(os.path.basename(j.out_dir), j) + 0.001 * ((j.seed * 7 + len(j.target)) % 5)
        json.dump({"config": vars(j), "test_at_best_val": acc, "gpu": "Tesla T4", "diag_summary": {"weight_max_mean": 3.0},
                   "test_by_class_at_best_val": {"correct": [acc * 100, 0], "images": [100, 0]}}, open(os.path.join(T.run_dir(j), "result.json"), "w"))


def test_summaries_and_decision_rules(tmp_path, capsys):
    base = {"perfect": .70, "random": .65, "class_only": .69, "within_class": .66, "class_prior": .68}
    for i, (change, want) in enumerate((({}, "STRONGER"), ({"class_prior": .65}, "SUPPORTED"), ({"class_only": .65, "within_class": .70}, "NOT SUPPORTED"), ({"class_only": .60}, "UNCLEAR"))):
        v = {**base, **change}
        # noise that differs between variants, so that intervals are not empty
        fake(str(tmp_path / str(i)), "A", lambda n, j: v.get(n.split("__")[-1], .6) + 1e-4 * ((hash_(n) + 3 * j.seed) % 7))
        R.summary_a(str(tmp_path / str(i)))
        out = capsys.readouterr().out
        assert "240 of 240" in out and out.count(f"accuracy: {want}") == 2 and "nan" not in out
    for i, (gain, want) in enumerate(((.05, "all shares are below one third"), (.15, "above one third for pacs lambda 3"))):
        fake(str(tmp_path / f"b{i}"), "B", lambda n, j: .85 if n == "direct" else .6 + (gain if "perfect" in n else 0) + 1e-4 * ((hash_(n) + 3 * j.seed) % 7))
        R.summary_b(str(tmp_path / f"b{i}"))
        out = capsys.readouterr().out
        assert "200 of 200" in out and want in out
    R.summary_a(str(tmp_path / "nothing"))
    assert capsys.readouterr().out.count("VERDICT, ") == 4


def hash_(n):
    return sum(map(ord, n))
