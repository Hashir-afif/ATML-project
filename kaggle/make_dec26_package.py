"""Build the package for the teammate who runs the jobs of 26 December:  python kaggle/make_dec26_package.py --features data --to ../ATML-dec26-package

Writes atml-dec26-data.zip (the private Kaggle dataset: code and features), three notebooks and KAGGLE_RUN_ME.md, and lists every file. Contains no
tokens, no raw results and no preference texts.
"""
import argparse
import glob
import hashlib
import json
import os
import re
import shutil
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CODE = ["tgp/*.py", "headroom/*.py", "scripts/run_dec26.py", "kaggle/run_dec26.py", "DEC26.md"]
FEATURES = {"pacs_resnet18_feats.pt": "873154e352867f8cb3576b6b63d2855a6aae7e4bf233337e1f6bcac81dfb00c2", "officehome_resnet18_feats.pt": None, "shp14.pt": None}
TITLES = {"A": ("is it the class mix?", "240 short runs on PACS", "2 to 3 hours"), "B": ("does stronger weighting recover more?", "200 short runs on PACS and Office-Home", "1.5 to 2.5 hours"),
          "C": ("do more judge domains help?", "30 parts on Reddit preference pairs", "1 to 2 hours")}
CELL = '''# ATML project, 26 December, job {job}. Nothing to change here: press "Save Version" -> "Save & Run All (Commit)".
import glob, os, shutil, sys, zipfile
found = glob.glob("/kaggle/input/**/kaggle/run_dec26.py", recursive=True)
if not found:  # the dataset may still be one zip file
    for z in glob.glob("/kaggle/input/**/atml-dec26-data.zip", recursive=True):
        zipfile.ZipFile(z).extractall("/tmp/atml-data")
    found = glob.glob("/tmp/atml-data/**/kaggle/run_dec26.py", recursive=True)
if not found:
    raise SystemExit("STOP: the dataset 'atml-dec26-data' is not attached. Use 'Add Input', then run again.")
code = os.path.dirname(os.path.dirname(found[0]))
features = os.path.join(os.path.dirname(code), "features")
shutil.copytree(code, "/tmp/repo", dirs_exist_ok=True)
!{{sys.executable}} -u /tmp/repo/kaggle/run_dec26.py --job {job} --features_dir "{{features}}"
'''


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def notebook(job):
    q, what, hours = TITLES[job]
    md = (f"# Job {job}: {q}\n\n{what}, about {hours} on GPU T4 x2.\n\n1. Input: the private dataset `atml-dec26-data`\n2. Settings: Accelerator **GPU T4 x2**. Internet can stay off\n"
          f"3. **Save Version -> Save & Run All (Commit)**\n\nAt the end the log says `COMPLETE`. Download **results_{job}.zip** from the Output tab and send it back.")
    return {"cells": [{"cell_type": "markdown", "metadata": {}, "source": md.splitlines(True)},
                      {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": CELL.format(job=job).splitlines(True)}],
            "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"},
                         "kaggle": {"accelerator": "nvidiaTeslaT4", "isGpuEnabled": True, "isInternetEnabled": False, "dataSources": []}}, "nbformat": 4, "nbformat_minor": 5}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", nargs="+", default=["data"], help="folders that hold the feature files")
    ap.add_argument("--to", required=True)
    a = ap.parse_args()
    os.makedirs(a.to, exist_ok=True)
    files = []
    for pattern in CODE:
        got = sorted(glob.glob(os.path.join(ROOT, pattern)))
        assert got, pattern
        files += [(p, "code/" + os.path.relpath(p, ROOT).replace(os.sep, "/")) for p in got]
    for _, name in files:
        text = open(os.path.join(ROOT, name[5:]), encoding="utf-8").read()
        assert not re.search(r"KAGGLE_API_TOKEN\s*=|ghp_\w{20}|github_pat_|hf_[A-Za-z]{30}|KGAT_\w{10}|@gmail", text), name
    for f, want in FEATURES.items():
        p = next(os.path.join(d, f) for d in a.features if os.path.exists(os.path.join(d, f)))
        got = sha(p)
        assert want in (None, got), f"{f} is not the original file"
        files.append((p, "features/" + f))
        print(f"{f}: SHA-256 {got}")
    path = os.path.join(a.to, "atml-dec26-data.zip")
    with zipfile.ZipFile(path + ".tmp", "w") as z:
        for p, name in files:
            z.write(p, name, zipfile.ZIP_STORED if name.startswith("features/") else zipfile.ZIP_DEFLATED)
    os.replace(path + ".tmp", path)
    for job in TITLES:
        with open(os.path.join(a.to, f"job_{job}.ipynb"), "w", encoding="utf-8", newline="\n") as f:
            json.dump(notebook(job), f, indent=1)
    shutil.copy(os.path.join(ROOT, "KAGGLE_RUN_ME.md"), a.to)
    with zipfile.ZipFile(path) as z:
        for i in z.infolist():
            print(f"  {i.file_size / 1e6:9.2f} MB  {i.filename}")
    print(f"{path}: {os.path.getsize(path) / 1e6:.0f} MB, {len(files)} files")


if __name__ == "__main__":
    main()
