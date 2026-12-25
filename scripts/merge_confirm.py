"""Check every docs/results/fixes/confirm_shard_*.zip against its run list and settings, unpack the good ones, print the table.

    python scripts/merge_confirm.py
"""
import glob
import json
import os
import re
import sys
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path[:0] = [ROOT, os.path.join(ROOT, "scripts")]
import run_fixes  # noqa: E402
from tgp.train import get_args  # noqa: E402

IGNORE = {"out_dir", "features", "images", "device"}


def main():
    jobs = [get_args(j) for j in run_fixes.build("confirm", "results/fixes")]
    default = vars(get_args(["--method", "erm", "--target", "sketch"]))  # for options added after a zip was made
    done = set()
    for path in sorted(glob.glob("docs/results/fixes/confirm_shard_*.zip")):
        k = int(re.search(r"shard_(\d)", path).group(1))
        want = {(os.path.basename(a.out_dir), a.target, a.seed): vars(a) for a in jobs[k::5]}
        z, got, bad = zipfile.ZipFile(path), set(), []
        for n in z.namelist():
            if n.endswith("result.json"):
                c, name = json.loads(z.read(n))["config"], n.split("/")[3]
                key = (name, c["target"], c["seed"])
                got.add(key)
                bad += [(key, "not in this shard")] if key not in want else [
                    (key, o, c.get(o), v) for o, v in want[key].items() if o not in IGNORE and c.get(o, default[o]) != v]
        ok = got == set(want) and not bad
        print(f"shard {k}: {len(got)}/12 runs, {'OK' if ok else 'PROBLEM'}", *([] if ok else [sorted(set(want) - got), bad[:5]]))
        if ok:
            z.extractall(".")
            done.add(k)
    print("shards still missing:", sorted(set(range(5)) - done) or "none")
    if done:
        run_fixes.summary("confirm", "results/fixes")


if __name__ == "__main__":
    main()
