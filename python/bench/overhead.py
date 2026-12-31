"""Time of small calls next to scikit-learn's, in microseconds: the median of many repetitions. bench/overhead.py [NAME...]"""
import sys
import time
import warnings

import numpy as np
import sklearn.ensemble
import sklearn.linear_model
import sklearn.tree

import orge.ensemble
import orge.linear_model
import orge.tree

warnings.simplefilter("ignore")
r = np.random.RandomState(0)
X, w = r.randn(2000, 10), r.randn(10)
y = X @ w + r.randn(2000)
CASES = [
    ("Ridge", {}), ("Lasso", {"alpha": 0.1}), ("LogisticRegression", {}), ("SGDClassifier", {}), ("DecisionTreeRegressor", {"max_depth": 8}), ("DecisionTreeClassifier", {"max_depth": 8}),
    ("RandomForestRegressor", {"n_estimators": 100, "max_depth": 8, "n_jobs": 1}), ("GradientBoostingRegressor", {}), ("HistGradientBoostingRegressor", {}), ("HistGradientBoostingClassifier", {}),
]


def median(f, seconds=0.4):
    times, end = [], time.perf_counter() + seconds
    while time.perf_counter() < end or len(times) < 5:
        t = time.perf_counter()
        f()
        times.append(time.perf_counter() - t)
    return np.median(times) * 1e6


def find(package, name):
    return next(getattr(m, name) for m in (package.linear_model, package.tree, package.ensemble) if name in m.__all__)


print(f"{'':32} {'predict 1 row':>19} {'predict 100 rows':>19} {'fit 100 rows':>21}\n{'':32}" + "      ours    theirs" * 3)
for name, params in CASES:
    if sys.argv[1:] and name not in sys.argv[1:]:
        continue
    target = (y > 0).astype(int) if "Classifier" in name or name == "LogisticRegression" else y
    if "random_state" in find(sklearn, name)().get_params():
        params["random_state"] = 0
    row = []
    models = [find(p, name)(**params).fit(X, target) for p in (orge, sklearn)]
    for f in (lambda m: m.predict(X[:1]), lambda m: m.predict(X[:100]), lambda m: type(m)(**params).fit(X[:100], target[:100])):
        row += [median(lambda: f(m)) for m in models]
    print(f"{name:32}" + "".join(f"{v:10.0f}" for v in row))
