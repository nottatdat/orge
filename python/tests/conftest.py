"""Shared data. The tests run against the installed package; the comparisons with the reference build need ORGE_REFERENCE, the
directory with its `orge` and `liborge.so` (by default the project's), and are skipped without it. learn/ tests `orge.linear_model`, `orge.tree`
and `orge.ensemble`, and is left out without scikit-learn."""

import importlib.util
import os
import pathlib
import subprocess
import sys
import warnings

import numpy as np
import pytest

REFERENCE = pathlib.Path(os.environ.get("ORGE_REFERENCE", pathlib.Path(__file__).parents[2] / ".versions/reference"))
collect_ignore = [] if importlib.util.find_spec("sklearn") else ["learn"]
CITIES = np.array(["Huế", "oslo", "lima", "", "rome", "a,b"], object)


@pytest.fixture(scope="session")
def rng():
    return np.random.RandomState(7)


@pytest.fixture(scope="session")
def data():
    """Features with missing values, and a target of each kind."""
    r = np.random.RandomState(0)
    X = r.normal(size=(3000, 6)).astype("f4")
    X[r.rand(*X.shape) < 0.1] = np.nan
    f = np.nan_to_num(X[:, 0] + X[:, 1] ** 2)
    real = (f + r.normal(size=3000)).astype("f4")
    return dict(X=X, real=real, binary=(real > 1).astype("f4"), classes=np.digitize(real, [0, 1.5]).astype("f4"),
                rank=np.digitize(real, [0, 1, 2]).astype("f4"), group=np.full(150, 20), weight=r.rand(3000).astype("f4"))


@pytest.fixture(scope="session")
def towns():
    """A numeric feature and two text features that decide the target. Rows from 2000 on are for evaluation."""
    r = np.random.RandomState(1)
    city, kind, x = r.randint(0, 6, 3000), r.randint(0, 40, 3000), r.normal(size=3000)
    y = ((city % 2) * 2 + (kind % 3 == 0) * 2 + x * 0.5 + r.normal(size=3000) * 0.5 > 1).astype("f4")
    return dict(x=x, city=CITIES[city], kind=np.array([f"k{k}" for k in kind], object), y=y)


@pytest.fixture
def reference(tmp_path):
    """Runs the reference command with arguments; arrays and texts among them become files."""
    if not (REFERENCE / "orge").exists():
        pytest.skip("no reference build")

    def run(command, **arguments):
        words = [str(REFERENCE / "orge"), command]
        for i, (key, value) in enumerate(arguments.items()):
            key = key.replace("__", ".")
            if isinstance(value, np.ndarray):
                np.save(tmp_path / f"{i}.npy", value.astype("f4"))
                value = tmp_path / f"{i}.npy"
            words.append(f"{key}={value}")
        done = subprocess.run(words, capture_output=True, text=True)
        assert done.returncode == 0, done.stderr
        return done.stdout

    run.dir = tmp_path
    return run


@pytest.fixture(autouse=True)
def as_before(request):
    """Tests in learn/ leave no patch and no matrix library behind, and do not show the warnings about old names."""
    if request.path.parent.name != "learn":
        yield
        return
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        yield
    sys.modules["orge"].unpatch_sklearn()
    sys.modules["orge._backend"]._everywhere = None
