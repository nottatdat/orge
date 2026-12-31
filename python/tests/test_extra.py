"""`import orge` needs only numpy, and the parts that need more say so."""

import subprocess
import sys

import pytest

HEAVY = "('sklearn', 'scipy', 'joblib', 'threadpoolctl', 'pandas')"
TRAIN = "import numpy as np, orge; X = np.eye(8); orge.train({}, orge.Dataset(X, X[:, 0]), 2).predict(X)"


def run(code):
    return subprocess.run([sys.executable, "-W", "ignore", "-c", code], capture_output=True, text=True)


def test_boosting_imports_only_numpy():
    out = run(f"{TRAIN}; import sys; print([m for m in {HEAVY} if m in sys.modules])")
    assert out.stdout.strip() == "[]", out.stderr


@pytest.mark.parametrize(
    "code", ["import orge.linear_model", "from orge.tree import DecisionTreeClassifier", "from orge import ensemble", "orge.OrgeClassifier", "orge.show_backend()", "orge.patch_sklearn()"]
)
def test_the_error_names_the_extra(code):
    out = run(f"import sys; sys.modules['sklearn'] = None; {TRAIN}; {code}")
    assert out.stderr.strip().endswith('ImportError: this part of orge needs scikit-learn: pip install "pyorge[scikit-learn]"')


def test_too_old():
    out = run("import sys, types; sys.modules['sklearn'] = m = types.ModuleType('sklearn'); m.__version__ = '1.5.2'; import orge.tree")
    assert "needs scikit-learn 1.6 or newer, and 1.5.2 is installed" in out.stderr


def test_dir_and_unknown_names():
    import orge

    assert {"linear_model", "tree", "ensemble", "patch_sklearn", "OrgeClassifier", "train"} <= set(dir(orge))
    with pytest.raises(AttributeError, match="no attribute 'nothing'"):
        orge.nothing
