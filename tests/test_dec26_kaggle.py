"""The Kaggle launcher of 26 December: resume from a folder or a zip, never overwrite, and notebooks that are valid and need no editing."""
import ast
import importlib.util
import json
import os
import zipfile

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")


def module(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, "kaggle", name + ".py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


L, M = module("run_dec26"), module("make_dec26_package")


def put(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(text)


def test_restore_from_folder_and_zip(tmp_path):
    inp, base = str(tmp_path / "in"), str(tmp_path / "work" / "dec26")
    run = "pacs/perfect/oracle/sketch/seed{}/result.json"
    put(os.path.join(inp, "nb", "dec26", "A", run.format(0)), "folder")
    put(os.path.join(inp, "nb", "dec26", "A", run.format(5) + ".tmp"), "half a run")
    put(os.path.join(inp, "nb", "dec26", "B", run.format(4)), "other job")
    os.makedirs(os.path.join(inp, "zipped"))
    with zipfile.ZipFile(os.path.join(inp, "zipped", "results_A.zip"), "w") as z:
        z.writestr("A/" + run.format(1), "zip")
        z.writestr("A/" + run.format(2), "zip")
        z.writestr("jobA_gpu0.log", "log")
        z.writestr("A/../../../evil/result.json", "outside")
    put(os.path.join(base, "A", run.format(2)), "mine")
    assert L.restore("A", inp, base) == 2
    got = {s: open(os.path.join(base, "A", run.format(s))).read() for s in range(3)}
    assert got == {0: "folder", 1: "zip", 2: "mine"}
    assert not os.path.exists(os.path.join(base, "B")) and not os.path.exists(tmp_path / "evil") and not os.path.exists(tmp_path / "work" / "evil")
    assert L.restore("A", inp, base) == 0
    put(os.path.join(inp, "nb", "dec26", "C", "seed0_t.json"), "{}")
    assert L.restore("C", inp, base) == 1


def test_notebooks():
    for job in "ABC":
        n = json.loads(json.dumps(M.notebook(job)))
        code = "".join(n["cells"][1]["source"])
        assert f"--job {job} " in code and n["nbformat"] == 4 and n["metadata"]["kaggle"]["isInternetEnabled"] is False
        ast.parse("\n".join(line for line in code.splitlines() if not line.startswith("!")))
