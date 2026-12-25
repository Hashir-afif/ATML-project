"""Preference pairs for the Headroom pilot: one table per dataset, one row per pair.

Columns: domain, split ("train" / "heldout" / "band"), group (the post or conversation; never split across sides),
prompt, chosen, rejected, ratio (SHP score ratio; NaN for HH). "band" rows (SHP only) are a second sample of the
training file for E2, with the same number of pairs in every score-ratio band and domain. The main training sample
holds only about 520 pairs in its smallest band, too few to train on.

    python -m headroom.data shp        # builds headroom/cache/shp_pairs.parquet and prints checks
    python -m headroom.data hh
"""
import gzip
import hashlib
import json
import os
import sys
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.environ.get("HEADROOM_CACHE", os.path.join(HERE, "cache"))
REVISION = {"stanfordnlp/SHP": "e94b5f32602712d78ed494fe79105b1959396686",
            "Anthropic/hh-rlhf": "09be8c5bbc57cb3887f3a9732ad6aa7ec602a1fa"}
MAX_TRAIN, MAX_HELDOUT, MAX_PER_GROUP, N_DOMAINS = 8000, 2000, 5, 6
HH_DOMAINS = ["harmless-base", "helpful-base", "helpful-online", "helpful-rejection-sampled"]
BANDS = {"1.0-1.25": (1.0, 1.25), "1.25-2": (1.25, 2.0), "2+": (2.0, float("inf"))}
MARK = "\n\nAssistant:"


def fetch(repo, name):
    from huggingface_hub import hf_hub_download
    return hf_hub_download(repo, name, repo_type="dataset", revision=REVISION[repo])


def rng_for(*key):
    """Stable generator for a named purpose (Python's hash() changes between processes)."""
    return np.random.default_rng(int(hashlib.sha256(repr(key).encode()).hexdigest()[:15], 16))


def capped_sample(groups, n, per_group, rng):
    """Positions of at most `n` rows in random order, with at most `per_group` from any group."""
    seen, keep = Counter(), []
    for i in rng.permutation(len(groups)):
        if len(keep) == n:
            break
        if per_group is None or seen[groups[i]] < per_group:
            seen[groups[i]] += 1
            keep.append(i)
    return np.sort(np.array(keep, dtype=np.int64))


def _jsonl(path):
    with (gzip.open(path, "rt", encoding="utf-8") if path.endswith(".gz") else open(path, encoding="utf-8")) as f:
        for line in f:
            yield json.loads(line)


def build_shp():
    from huggingface_hub import HfApi
    files = HfApi().list_repo_files("stanfordnlp/SHP", repo_type="dataset", revision=REVISION["stanfordnlp/SHP"])
    names = sorted({f.split("/")[0] for f in files if f.endswith("/train.json")})
    sizes = {}
    for d in names:
        with open(fetch("stanfordnlp/SHP", f"{d}/train.json"), "rb") as f:
            sizes[d] = sum(1 for _ in f)
    print("training pairs per domain:", dict(sorted(sizes.items(), key=lambda kv: -kv[1])))
    out, checks, bands = [], Counter(), {}
    top = sorted(names, key=lambda k: (-sizes[k], k))[:N_DOMAINS]
    for d in top:  # E2 sample: capped at MAX_PER_GROUP pairs per post within a band
        rows = [(r["post_id"], r["score_ratio"]) for r in _jsonl(fetch("stanfordnlp/SHP", f"{d}/train.json"))]
        which = band_of(np.array([r for _, r in rows]))
        for b in BANDS:
            pos = np.flatnonzero(which == b)
            bands[d, b] = pos[capped_sample([rows[i][0] for i in pos], len(pos), MAX_PER_GROUP, rng_for("shp-band", d, b))]
    size = min(min(map(len, bands.values())), MAX_TRAIN)
    print(f"E2: {size} pairs per band and domain (available: {({f'{d} {b}': len(v) for (d, b), v in bands.items()})})")
    bands = {(d, b): set(rng_for("shp-band-size", d, b).choice(v, size, replace=False).tolist()) for (d, b), v in bands.items()}
    for d in top:
        for split, file, n, cap in (("train", "train", MAX_TRAIN, MAX_PER_GROUP), ("heldout", "test", MAX_HELDOUT, None)):
            path = fetch("stanfordnlp/SHP", f"{d}/{file}.json")
            ids = [r["post_id"] for r in _jsonl(path)]
            keep = set(capped_sample(ids, n, cap, rng_for("shp", d, split)).tolist())
            for i, r in enumerate(_jsonl(path)):
                checks["rows"] += 1
                a_wins = r["labels"] == 1
                checks["label 1 = A has the higher score"] += (r["score_A"] > r["score_B"]) == a_wins
                checks["equal scores"] += r["score_A"] == r["score_B"]
                hi, lo = max(r["score_A"], r["score_B"]), min(r["score_A"], r["score_B"])
                checks["ratio = high / low"] += lo > 0 and abs(hi / lo - r["score_ratio"]) < 1e-6 * r["score_ratio"]
                assert r["domain"].rsplit("_", 1) == [d, file], r["domain"]
                a, b = r["human_ref_A"], r["human_ref_B"]
                row = (r["post_id"], r["history"], a if a_wins else b, b if a_wins else a, r["score_ratio"])
                if i in keep:
                    out.append((d, split, *row))
                if split == "train" and any(i in bands[d, k] for k in BANDS):
                    out.append((d, "band", *row))
    print("label checks:", dict(checks))
    if checks["label 1 = A has the higher score"] != checks["rows"]:
        print("WARNING: labels do not always agree with the scores")
    return pd.DataFrame(out, columns=["domain", "split", "group", "prompt", "chosen", "rejected", "ratio"])


def split_hh(text):
    """(prompt, response): the prompt is everything up to and including the last '\\n\\nAssistant:'."""
    i = text.rfind(MARK)
    return (None, None) if i < 0 else (text[:i + len(MARK)], text[i + len(MARK):].strip())


def first_turn(prompt):
    """Opening human message. Turns of one conversation share it, so it is the unit that must not be split."""
    return " ".join(prompt.split(MARK)[0].replace("\n\nHuman:", "").split()).lower()


def build_hh():
    raw, drops = [], Counter()
    for d in HH_DOMAINS:
        for split, file in (("train", "train"), ("heldout", "test")):
            for r in _jsonl(fetch("Anthropic/hh-rlhf", f"{d}/{file}.jsonl.gz")):
                (pc, c), (pr, j) = split_hh(r["chosen"]), split_hh(r["rejected"])
                why = ("no assistant turn" if pc is None or pr is None else "prompts differ" if pc != pr
                       else "empty response" if not c or not j else "identical responses" if c == j else None)
                if why:
                    drops[why] += 1
                    continue
                raw.append((d, split, first_turn(pc), pc, c, j))
    df = pd.DataFrame(raw, columns=["domain", "split", "group", "prompt", "chosen", "rejected"])
    many = df.groupby("group")["domain"].nunique()
    shared = df["group"].isin(many[many > 1].index)
    drops["opening message in several domains"] = int(shared.sum())
    df = df[~shared]
    # Nearly every opening in the test files also occurs in the train files, so the original split leaks. Pool both
    # files and hold out 10% of the openings instead.
    test = df["split"] == "heldout"
    leak = df.loc[test, "group"].isin(set(df.loc[~test, "group"])).mean()
    names = np.unique(df["group"])
    held = names[rng_for("hh", "heldout").permutation(len(names))[:len(names) // 10]]
    df["split"] = np.where(df["group"].isin(held), "heldout", "train")
    df = df.reset_index(drop=True)
    print(f"{leak:.0%} of the original test pairs share an opening with the train files; split again by opening")
    print("dropped:", dict(drops), "| kept", len(df))
    parts = []
    for d in HH_DOMAINS:
        for split, n, cap in (("train", MAX_TRAIN, MAX_PER_GROUP), ("heldout", MAX_HELDOUT, None)):
            part = df[(df["domain"] == d) & (df["split"] == split)]
            parts.append(part.iloc[capped_sample(part["group"].tolist(), n, cap, rng_for("hh", d, split))])
    df = pd.concat(parts, ignore_index=True)
    df["ratio"] = np.nan
    return df


def check(df):
    """Leak checks that must hold for every dataset."""
    where = defaultdict(set)
    for d, s, g in zip(df["domain"], df["split"], df["group"]):
        where[g].add((d, "train" if s == "band" else s))
    bad = [g for g, w in where.items() if len(w) > 1]
    assert not bad, f"{len(bad)} groups appear in more than one domain or split, e.g. {bad[:3]}"
    prompts = df.groupby("prompt")["group"].nunique()
    if (prompts > 1).any():
        print(f"note: {(prompts > 1).sum()} prompt texts belong to more than one group")


def band_of(ratio):
    return np.select([ratio < 1.25, ratio < 2.0], ["1.0-1.25", "1.25-2"], "2+")


def load(name):
    path = os.path.join(CACHE, f"{name}_pairs.parquet")
    if not os.path.exists(path):
        df = {"shp": build_shp, "hh": build_hh}[name]()
        # same post text under two ids (reposts): keep one group id per prompt text, drop cross-domain repeats
        if name == "shp":
            n = df.assign(split=df["split"].replace("band", "train")).groupby("prompt")[["domain", "split"]].nunique()
            multi = n.index[(n["domain"] > 1) | (n["split"] > 1)]
            print(f"dropping {df['prompt'].isin(multi).sum()} pairs whose post text repeats across domains or splits")
            df = df[~df["prompt"].isin(multi)].reset_index(drop=True)
            df["group"] = df.groupby("prompt")["group"].transform("first")
        check(df)
        os.makedirs(CACHE, exist_ok=True)
        df.to_parquet(path + ".tmp", index=False)
        os.replace(path + ".tmp", path)
    return pd.read_parquet(path)


def describe(df):
    t = df.groupby(["domain", "split"]).agg(pairs=("group", "size"), groups=("group", "nunique"),
                                            chosen_chars=("chosen", lambda s: s.str.len().mean()),
                                            rejected_chars=("rejected", lambda s: s.str.len().mean()))
    print(t.round(0).to_string())
    if df["ratio"].notna().any():
        for split in ("train", "band"):
            tr = df[df["split"] == split]
            print(f"\npairs per score_ratio band, split '{split}':")
            print(pd.crosstab(tr["domain"], band_of(tr["ratio"].values)).to_string())


if __name__ == "__main__":
    describe(load(sys.argv[1]))
