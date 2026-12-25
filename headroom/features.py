"""Frozen language-model features: mean last-layer hidden state over the RESPONSE tokens of prompt + response.

Each distinct (prompt, response) text is run once. Work is saved in chunks, so a stopped run continues where it
left off. Texts are sorted by length before batching, which avoids most padding.

    python -m headroom.features shp --time_only          # time 1,000 pairs and print the estimate
    python -m headroom.features shp --max_minutes 60     # refuse to start if the estimate is longer
    python -m headroom.features shp --part 0/2 --device cuda:0     # one process per GPU
"""
import argparse
import hashlib
import json
import os
import time

import numpy as np
import torch

from . import data

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
MODEL_REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
MAX_LEN = 512
CHUNK = 4096


def text_key(prompt, response):
    return hashlib.sha1((prompt + "\x00" + response).encode("utf-8")).hexdigest()


def unique_texts(df):
    """Distinct (prompt, response) texts, plus for each pair the row number of its chosen and rejected text."""
    index, texts = {}, []

    def add(p, r):
        k = text_key(p, r)
        if k not in index:
            index[k] = len(texts)
            texts.append((p, r))
        return index[k]
    c = np.array([add(p, r) for p, r in zip(df["prompt"], df["chosen"])])
    j = np.array([add(p, r) for p, r in zip(df["prompt"], df["rejected"])])
    return texts, c, j


def encode(tok, prompt, response, max_len=MAX_LEN):
    """Token ids and the number of response tokens. Too long: cut the START of the prompt, then the response's end."""
    r = tok("\n\n" + response.strip(), add_special_tokens=False)["input_ids"][:max_len]
    p = tok(prompt.strip(), add_special_tokens=False)["input_ids"]
    room = max_len - len(r)
    return (p[-room:] if room > 0 else []) + r, len(r)


@torch.no_grad()
def embed(model, ids, n_resp, device, pad=0):
    """Right-padded batch -> mean of the last hidden layer over the response tokens, in fp32."""
    longest = max(map(len, ids))
    x = torch.full((len(ids), longest), pad, dtype=torch.long)
    att, resp = torch.zeros_like(x), torch.zeros(len(ids), longest)
    for i, (t, n) in enumerate(zip(ids, n_resp)):
        x[i, :len(t)] = torch.tensor(t)
        att[i, :len(t)] = 1
        resp[i, len(t) - n:len(t)] = 1
    h = model(input_ids=x.to(device), attention_mask=att.to(device)).last_hidden_state.float()
    resp = resp.to(device)
    return ((h * resp[..., None]).sum(1) / resp.sum(1, keepdim=True)).cpu()


def batches(lengths, max_tokens=24_000, max_items=128):
    """Groups of positions with similar length and a bounded padded size."""
    out, cur = [], []
    for i in np.argsort(-np.asarray(lengths), kind="stable"):
        if cur and (len(cur) == max_items or (len(cur) + 1) * lengths[cur[0]] > max_tokens):
            out.append(cur)
            cur = []
        cur.append(int(i))
    return out + [cur] if cur else out


def load_model(device):
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL, revision=MODEL_REVISION)
    model = AutoModel.from_pretrained(MODEL, revision=MODEL_REVISION, torch_dtype=torch.float16)
    return tok, model.to(device).eval()


def run_texts(tok, model, texts, device):
    enc = [encode(tok, p, r) for p, r in texts]
    out = torch.zeros(len(texts), model.config.hidden_size, dtype=torch.float16)
    for b in batches([len(t) for t, _ in enc]):
        out[b] = embed(model, [enc[i][0] for i in b], [enc[i][1] for i in b], device).half()
    if not torch.isfinite(out).all():
        raise RuntimeError("non-finite features (fp16 overflow?)")
    return out


def extract(name, part=(0, 1), device="cuda", max_minutes=None, time_only=False):
    df = data.load(name)
    texts, _, _ = unique_texts(df)
    folder = os.path.join(data.CACHE, f"{name}_chunks")
    os.makedirs(folder, exist_ok=True)
    starts = list(range(0, len(texts), CHUNK))[part[0]::part[1]]
    todo = [s for s in starts if not os.path.exists(os.path.join(folder, f"{s:07d}.pt"))]
    print(f"{name}: {len(df)} pairs, {len(texts)} distinct texts, {len(todo)}/{len(starts)} chunks to do", flush=True)
    if not todo:
        return
    tok, model = load_model(device)
    sample = [texts[i] for i in data.rng_for("timing", name).choice(len(texts), min(2000, len(texts)), replace=False)]
    run_texts(tok, model, sample[:64], device)  # warm-up
    t = time.time()
    run_texts(tok, model, sample, device)
    sec = time.time() - t
    minutes = sec / len(sample) * sum(min(CHUNK, len(texts) - s) for s in todo) / 60
    print(f"timing: 1,000 pairs (2,000 texts) in {sec:.0f} s -> about {minutes:.0f} min for this process", flush=True)
    if time_only:
        return
    if max_minutes and minutes > max_minutes:
        raise SystemExit(f"estimate {minutes:.0f} min is over the limit of {max_minutes} min; nothing extracted")
    for k, s in enumerate(todo, 1):
        f = run_texts(tok, model, texts[s:s + CHUNK], device)
        path = os.path.join(folder, f"{s:07d}.pt")
        torch.save(f, path + ".tmp")
        os.replace(path + ".tmp", path)
        print(f"chunk {k}/{len(todo)} done, {(time.time() - t) / 60:.1f} min", flush=True)


def assemble(name):
    """One file: diffs [pairs, D] = feature(chosen) - feature(rejected), aligned with data.load(name)."""
    df = data.load(name)
    texts, c, j = unique_texts(df)
    folder = os.path.join(data.CACHE, f"{name}_chunks")
    paths = [os.path.join(folder, f"{s:07d}.pt") for s in range(0, len(texts), CHUNK)]
    missing = [p for p in paths if not os.path.exists(p)]
    if missing:
        raise SystemExit(f"{len(missing)} chunks missing, e.g. {missing[0]}")
    f = torch.cat([torch.load(p) for p in paths]).float()
    assert len(f) == len(texts)
    out = os.path.join(data.CACHE, f"{name}_features.pt")
    keys = hashlib.sha1("".join(text_key(p, r) for p, r in texts).encode()).hexdigest()
    torch.save({"features": f.half(), "chosen": torch.from_numpy(c), "rejected": torch.from_numpy(j), "texts_sha1": keys,
                "model": MODEL, "revision": MODEL_REVISION, "max_len": MAX_LEN}, out)
    print("wrote", out, tuple(f.shape), json.dumps({"model": MODEL, "revision": MODEL_REVISION}))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("name", choices=["shp", "hh"])
    ap.add_argument("--part", default="0/1")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max_minutes", type=float)
    ap.add_argument("--time_only", action="store_true")
    ap.add_argument("--assemble", action="store_true")
    a = ap.parse_args()
    if a.assemble:
        assemble(a.name)
    else:
        extract(a.name, tuple(map(int, a.part.split("/"))), a.device, a.max_minutes, a.time_only)
