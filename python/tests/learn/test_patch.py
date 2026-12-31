"""The switch for whole programs, and that it leaves nothing behind."""
import subprocess
import sys
import types

import numpy as np
import pytest
import sklearn.ensemble
import sklearn.linear_model
import sklearn.tree
from estimators import FUNCTIONS, MODULES, OURS, THEIRS, data

import orge
import orge.linear_model as L

Ridge = sklearn.linear_model.Ridge  # as a program that has imported it already
Mine = L.Lasso


def snapshot():
    return {(k, n): id(v) for k, m in list(sys.modules.items()) if isinstance(m, types.ModuleType) and k != "orge._patch" for n, v in list(vars(m).items()) if isinstance(v, type) or callable(v)}


def test_patch_and_back():
    before = snapshot()
    orge.patch_sklearn()
    for name, cls in OURS.items():
        module = next(k for k, m in MODULES.items() if name in m.__all__)
        assert getattr(getattr(sklearn, module), name) is cls
    assert Ridge is L.Ridge and Mine is L.Lasso
    from sklearn.linear_model import Lasso, ridge_regression

    assert Lasso is L.Lasso and ridge_regression is L.ridge_regression
    # scikit-learn's own parts keep their classes.
    assert sklearn.linear_model._ridge.Ridge is THEIRS["Ridge"] and sklearn.ensemble._forest.DecisionTreeClassifier is THEIRS["DecisionTreeClassifier"]
    orge.patch_sklearn()  # a second time changes nothing
    orge.unpatch_sklearn()
    assert Ridge is THEIRS["Ridge"] and Mine is L.Lasso
    after = snapshot()
    assert {k for k in before if after[k] != before[k]} == set()
    orge.unpatch_sklearn()
    assert snapshot() == after


def test_import_changes_nothing():
    code = "import sklearn.linear_model as m; a = dict(vars(m)); import orge, orge.linear_model, orge.tree, orge.ensemble; assert dict(vars(m)) == a"
    subprocess.run([sys.executable, "-c", code], check=True)


def test_context_manager():
    with orge.patched():
        assert sklearn.linear_model.Ridge is L.Ridge
        with orge.patched("Lasso"):
            assert sklearn.linear_model.Lasso is L.Lasso
        assert sklearn.linear_model.Ridge is L.Ridge
    assert sklearn.linear_model.Ridge is THEIRS["Ridge"]
    with pytest.raises(RuntimeError), orge.patched():
        raise RuntimeError
    assert sklearn.linear_model.Ridge is THEIRS["Ridge"]


def test_some_names():
    orge.patch_sklearn(["Ridge"])
    assert sklearn.linear_model.Ridge is L.Ridge and sklearn.linear_model.Lasso is THEIRS["Lasso"]
    orge.patch_sklearn("Lasso")
    assert sklearn.linear_model.Lasso is L.Lasso
    orge.unpatch_sklearn()
    assert sklearn.linear_model.Ridge is THEIRS["Ridge"] and sklearn.linear_model.Lasso is THEIRS["Lasso"]
    with pytest.raises(ValueError, match="Nonsense"):
        orge.patch_sklearn(["Ridge", "Nonsense"])
    assert sklearn.linear_model.Ridge is THEIRS["Ridge"]


def test_a_module_imported_meanwhile(tmp_path, monkeypatch):
    (tmp_path / "late_user.py").write_text("from sklearn.linear_model import Ridge\n")
    (tmp_path / "late_mixed.py").write_text("from orge.linear_model import Ridge\nfrom sklearn.linear_model import Lasso\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    with orge.patched():
        import late_mixed
        import late_user

        assert late_user.Ridge is L.Ridge
    assert late_user.Ridge is THEIRS["Ridge"]
    assert late_mixed.Ridge is L.Ridge


def test_fitted_models_live_on():
    X, y = data("Ridge")
    with orge.patched():
        m = Ridge().fit(X, y)
        import pickle

        text = pickle.dumps(m)
    assert type(m) is L.Ridge and np.array_equal(pickle.loads(text).predict(X), m.predict(X))


SCRIPT = """
import sys
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.ensemble import RandomForestClassifier, StackingClassifier, VotingClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.datasets import make_classification
import helper
if __name__ == "__main__":
    X, y = make_classification(200, random_state=0)
    m = GridSearchCV(RandomForestClassifier(5, random_state=0), {"max_depth": [2, 4]}, n_jobs=2, cv=2).fit(X, y)
    s = StackingClassifier([("a", RandomForestClassifier(3)), ("b", LogisticRegression())]).fit(X, y)
    print(type(m.best_estimator_).__module__.split(".")[0], type(s.final_estimator_).__module__.split(".")[0], helper.kind(), *sys.argv[1:])
"""


@pytest.mark.parametrize("how", ["file", "module"])
def test_command_line(tmp_path, how):
    (tmp_path / "program.py").write_text(SCRIPT)
    (tmp_path / "helper.py").write_text("from sklearn.tree import DecisionTreeRegressor as T\ndef kind(): return T.__module__.split('.')[0]\n")
    what = [str(tmp_path / "program.py")] if how == "file" else ["-m", "program"]
    out = subprocess.run([sys.executable, "-m", "orge", *what, "x", "--y"], cwd=tmp_path, capture_output=True, text=True)
    assert out.stdout.split() == ["orge", "sklearn", "orge", "x", "--y"], out.stderr
    assert subprocess.run([sys.executable, tmp_path / "program.py"], capture_output=True, text=True, check=True).stdout.split()[0] == "sklearn"


def test_command_line_without_a_program():
    out = subprocess.run([sys.executable, "-m", "orge"], capture_output=True, text=True)
    assert out.returncode == 2 and "python -m orge script.py" in out.stdout
