"""The package without numpy, SciPy, scikit-learn and threadpoolctl: the same results as with them."""

import importlib.metadata
import json
import math
import os
import pathlib
import subprocess
import sys

import pytest

import orge

LEARN = "sklearn,joblib,threadpoolctl"
SETS = {"no scikit-learn": LEARN, "no SciPy either": LEARN + ",scipy", "nothing": LEARN + ",scipy,numpy,pandas"}


def run(missing, folder):
    env = {**os.environ, "OMP_NUM_THREADS": "2"}
    env["PYTHONPATH"] = os.pathsep.join([str(pathlib.Path(orge.__file__).parents[1]), *filter(None, [env.get("PYTHONPATH")])])
    p = subprocess.run([sys.executable, str(pathlib.Path(__file__).with_name("alone_worker.py")), missing, str(folder / "m.json")], env=env, capture_output=True, text=True, cwd=folder)
    assert p.returncode == 0, p.stderr[-3000:]
    return json.loads(p.stdout)


@pytest.fixture(scope="module")
def usual(tmp_path_factory):
    pytest.importorskip("sklearn")
    return run("", tmp_path_factory.mktemp("usual"))


def same(a, b):
    """Equal, apart from the last digits of sums that numpy rounds in another order."""
    if isinstance(a, float) and isinstance(b, float):
        return a == b or a != a and b != b or math.isclose(a, b, rel_tol=2e-7, abs_tol=1e-12)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(map(same, a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    return type(a) is type(b) and a == b


def kind(entry, older):
    """Of an error only the type counts: the texts are our own. Alone, orge warns of changes as scikit-learn 1.10 does; older versions do not warn of all of them yet."""
    result, warned = entry
    warned = [w for w in warned if not older or w != "FutureWarning"]
    return [result[:2] if isinstance(result, list) and result and result[0] == "error" else result, warned]


@pytest.mark.parametrize("missing", SETS.values(), ids=SETS)
def test_same_results(usual, missing, tmp_path):
    alone = run(missing, tmp_path)
    assert usual.pop("info", [{"sklearn": True}])[0]["sklearn"]
    info = alone.pop("info")[0]
    assert not info["sklearn"] and info["numpy"] == ("numpy" not in missing.split(","))
    assert len(usual) > 2000 and usual.keys() == alone.keys()
    older = tuple(map(int, importlib.metadata.version("scikit-learn").split(".")[:2])) < (1, 10)
    wrong = {k: (usual[k], alone[k]) for k in usual if not same(kind(usual[k], older), kind(alone[k], older))}
    assert not wrong, f"{len(wrong)} of {len(usual)} differ:\n" + "\n".join(f"{k}\n  {str(a)[:300]}\n  {str(b)[:300]}" for k, (a, b) in list(wrong.items())[:40])
