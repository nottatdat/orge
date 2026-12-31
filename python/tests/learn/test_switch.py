"""Programs that run twice, once with each import: same types and shapes, and predictions as close as the solvers' tolerances allow."""
import inspect

import numpy as np
import pytest
import sklearn.datasets as D
from estimators import CLASSIFIERS, OURS, RANDOM, THEIRS
from sklearn.metrics import accuracy_score, r2_score
from sklearn.model_selection import train_test_split

from orge._compat import VERSION

SETS = {
    "diabetes": D.load_diabetes(return_X_y=True),
    "cancer": D.load_breast_cancer(return_X_y=True),
    "wine": D.load_wine(return_X_y=True),
    "wide": D.make_regression(60, 100, n_informative=10, noise=1.0, random_state=0),
}
CLASSES = ("cancer", "wine")
OTHERS = {
    "Ridge": [{"solver": s} for s in ("cholesky", "lsqr", "sparse_cg", "svd")] + [{"solver": "lbfgs", "positive": True}, {"fit_intercept": False}],
    "LogisticRegression": [{"solver": "newton-cg"}, {"solver": "newton-cholesky"}, {"class_weight": "balanced"}, {"l1_ratio": 1, "solver": "saga", "max_iter": 2000}],
    "HistGradientBoostingRegressor": [{"loss": "absolute_error"}, {"max_leaf_nodes": 7, "l2_regularization": 1.0}],
    "HistGradientBoostingClassifier": [{"learning_rate": 0.3, "max_depth": 3}],
    "GradientBoostingRegressor": [{"loss": "huber"}, {"max_depth": 5, "max_leaf_nodes": 8}],
    "DecisionTreeRegressor": [{"max_depth": 4}, {"criterion": "absolute_error", "max_depth": 4}, {"ccp_alpha": 20.0}],
    "DecisionTreeClassifier": [{"criterion": "entropy", "max_depth": 4}, {"max_leaf_nodes": 6}],
    "HuberRegressor": [{"epsilon": 2.0}],
    "SGDClassifier": [{"loss": "log_loss", "average": True}],
}
CASES = [(n, p) for n in OURS if not n.startswith("MultiTask") for p in ({}, *OTHERS.get(n, []))]


def program(cls, params, X, y, target_scale):
    A, B, a, b = train_test_split(X, y, random_state=0)
    kw = dict(params)
    names = inspect.signature(cls.__init__).parameters
    if "random_state" in names:
        kw["random_state"] = 0
    if "n_jobs" in names:
        kw["n_jobs"] = 2
    m = cls(**kw).fit(A, a)
    out = {k: getattr(m, k)(B) for k in ("predict", "predict_proba", "decision_function", "apply") if hasattr(m, k)}
    return m, out, m.score(B, b)


@pytest.mark.filterwarnings("ignore")
@pytest.mark.skipif(VERSION != (1, 10), reason="our defaults are those of scikit-learn 1.10")
@pytest.mark.parametrize("name, params", CASES, ids=lambda x: x if isinstance(x, str) else "-".join(f"{k}={v}" for k, v in x.items()) or "defaults")
def test_twice(name, params):
    for key, (X, y) in SETS.items():
        if (key in CLASSES) != (name in CLASSIFIERS):
            continue
        trees = OURS[name].__module__.split(".")[1] != "linear_model"
        if key == "wide" and (trees or name in ("LassoLarsIC", "ARDRegression", "HuberRegressor", "RANSACRegressor")):
            continue  # more columns than rows: not possible, not one solution, or for trees nothing but noise
        if key != "diabetes":
            X = (X - X.mean(0)) / X.std(0)
        if name in ("PoissonRegressor", "GammaRegressor", "TweedieRegressor"):
            y = np.abs(y) + 1
        (a, x, s), (b, z, t) = (program(c[name], params, X, y, np.std(y)) for c in (OURS, THEIRS))
        assert x.keys() == z.keys()
        for k in x:
            if k != "apply":
                assert (x[k].shape, x[k].dtype) == (z[k].shape, z[k].dtype), k
        if name in ("Lars", "LarsCV") and key in ("diabetes", "wide"):
            # scikit-learn's full path leaves the way here: with "wide", its coefficients reach 1e33. With "diabetes" it should end in least squares, as ours does.
            assert s > t and (name == "LarsCV" or key == "wide" or np.allclose(a.coef_, THEIRS["LinearRegression"]().fit(*train_test_split(X, y, random_state=0)[::2]).coef_))
            continue
        if trees or any(w in name for w in RANDOM):
            # Equal splits are chosen by chance. With other seeds, scikit-learn's own predictions differ as much, but not the quality.
            assert s > t - 0.12, (key, s, t)
        elif name in CLASSIFIERS:
            assert accuracy_score(x["predict"], z["predict"]) >= 0.97 and abs(s - t) < 0.03, (key, s, t)
        else:
            assert r2_score(z["predict"], x["predict"]) > 0.995, (key, s, t)
