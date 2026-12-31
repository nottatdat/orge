"""The package needs no other one, and does not import what a program does not ask for."""

import pathlib
import re
import subprocess
import sys

import pytest

import orge

HEAVY = "('sklearn', 'scipy', 'joblib', 'threadpoolctl', 'pandas')"
TRAIN = "import orge; X = [[i % 7, i % 3] for i in range(50)]; orge.train({}, orge.Dataset(X, [x[0] for x in X]), 2).predict(X)"


def run(code):
    return subprocess.run([sys.executable, "-W", "ignore", "-c", code], capture_output=True, text=True)


def test_boosting_imports_only_numpy():
    out = run(f"{TRAIN}; import sys; print([m for m in {HEAVY} if m in sys.modules])")
    assert out.stdout.strip() == "[]", out.stderr


def test_what_needs_scikit_learn_says_so():
    out = run(f"import sys; sys.modules['sklearn'] = None; {TRAIN}; orge.OrgeClassifier; orge.patch_sklearn()")
    assert out.stderr.strip().endswith("ImportError: scikit-learn is not installed, so there is nothing to patch: import the estimators from orge")
    out = run("import sys; sys.modules['sklearn'] = None; from orge.tree import plot_tree; plot_tree(None)")
    assert out.stderr.strip().endswith("ImportError: plot_tree needs scikit-learn: pip install scikit-learn")


def test_too_old():
    out = run("import sys, types; sys.modules['sklearn'] = m = types.ModuleType('sklearn'); m.__version__ = '1.5.2'; import orge.tree")
    assert "needs scikit-learn 1.6 or newer, or none at all, and 1.5.2 is installed" in out.stderr


def test_other_packages_are_imported_in_few_places():
    """Everything else goes through `_np` and `_sk`, so that it also runs without them."""
    root = pathlib.Path(orge.__file__).parent
    found = {p.relative_to(root).as_posix() for p in root.rglob("*.py") if re.search(r"^(import|from) (numpy|scipy|sklearn|joblib|threadpoolctl|pandas)\b", p.read_text(), re.MULTILINE)}
    assert not found


def test_dir_and_unknown_names():
    assert {"linear_model", "tree", "ensemble", "patch_sklearn", "OrgeClassifier", "train"} <= set(dir(orge))
    with pytest.raises(AttributeError, match="no attribute 'nothing'"):
        orge.nothing
