"""Rough training and prediction times against scikit-learn with the same number of threads. Not a benchmark: the machine does other work.

usage: OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 LOKY_MAX_CPU_COUNT=2 python time.py [parts of names, or =name, separated by commas]
ROWS=0.1 takes a tenth of the rows, ROWS=5 five times as many. ORGE_BACKEND chooses the matrix library, see blood.py."""
import os
import sys
import time
import warnings

import numpy as np
import scipy.sparse as sp
import sklearn.ensemble as E
import sklearn.linear_model as L
import sklearn.tree as T
from sklearn.datasets import make_classification, make_regression

import adapter
import blood

warnings.filterwarnings("ignore")
originals = {n: getattr(m, n) for m in (E, L, T) for n in m.__all__}
adapter.load()
THREADS = blood.THREADS
r = np.random.RandomState(0)
K = float(os.environ.get("ROWS", 1))
N, M, W, F = int(20000 * K), int(10000 * K), int(2000 * K), int(5000 * K)
Xr, yr = make_regression(N, 50, n_informative=20, noise=20.0, random_state=0)
Xw, yw = make_regression(W, 500, n_informative=50, noise=20.0, random_state=0)
Xc, yc = make_classification(N, 50, n_informative=15, flip_y=0.05, random_state=0)
Xm, ym = make_classification(M, 30, n_informative=15, n_classes=4, random_state=0)
Xs = sp.random(N, 5000, density=0.005, format="csr", random_state=r)
ys = Xs @ r.randn(5000) + 0.1 * r.randn(N)
yk = (ys > 0).astype(int)
yp = r.poisson(np.exp(0.01 * yr / yr.std())).astype(float)
yg = np.exp(0.3 * yr / yr.std()) * (0.5 + r.rand(N))
s = {"n_estimators": 50}
CASES = [
    ("LinearRegression", Xr, yr, {}), ("LinearRegression", Xw, yw, {}), ("LinearRegression", Xw[:, :100], yw, {"positive": True}), ("LinearRegression", Xs, ys, {}),
    ("Ridge", Xr, yr, {}), ("Ridge", Xs, ys, {}), ("Ridge", Xr, yr, {"solver": "sag"}), ("Ridge", Xw, yw, {"solver": "svd"}), ("RidgeCV", Xr, yr, {}), ("RidgeCV", Xw, yw, {}), ("RidgeClassifier", Xm, ym, {}),
    ("Lasso", Xr, yr, {}), ("Lasso", Xw, yw, {"alpha": 0.1}), ("Lasso", Xs, ys, {"alpha": 1e-4}), ("ElasticNet", Xr, yr, {"alpha": 0.01}), ("LassoCV", Xr, yr, {}), ("LassoCV", Xw, yw, {}),
    ("ElasticNetCV", Xw, yw, {}), ("MultiTaskLasso", Xw, np.column_stack([yw, yw[::-1]]), {}), ("LogisticRegression", Xc, yc, {}), ("LogisticRegression", Xm, ym, {}), ("LogisticRegression", Xs, yk, {}),
    ("LogisticRegression", Xc, yc, {"solver": "newton-cholesky"}), ("LogisticRegression", Xc, yc, {"solver": "saga", "l1_ratio": 1.0, "alpha": 1e-3}), ("LogisticRegression", Xc, yc, {"solver": "liblinear"}),
    ("LogisticRegressionCV", Xc, yc, {}), ("PoissonRegressor", Xr, yp, {}), ("GammaRegressor", Xr, yg, {}), ("SGDClassifier", Xc, yc, {}), ("SGDClassifier", Xs, yk, {}), ("SGDRegressor", Xr, yr, {}),
    ("Perceptron", Xc, yc, {}), ("HuberRegressor", Xr, yr, {}), ("QuantileRegressor", Xr[:W, :20], yr[:W], {"alpha": 0.01}), ("RANSACRegressor", Xr, yr, {}), ("TheilSenRegressor", Xr[:W, :5], yr[:W], {}),
    ("BayesianRidge", Xr, yr, {}), ("ARDRegression", Xr, yr, {}), ("Lars", Xw, yw, {}), ("LassoLars", Xw, yw, {}), ("LassoLarsIC", Xr, yr, {}), ("LarsCV", Xr, yr, {}), ("LassoLarsCV", Xr, yr, {}), ("OrthogonalMatchingPursuit", Xw, yw, {}),
    ("OrthogonalMatchingPursuitCV", Xw, yw, {}),
    ("DecisionTreeClassifier", Xc, yc, {}), ("DecisionTreeRegressor", Xr, yr, {}), ("DecisionTreeRegressor", Xs[:F, :500], ys[:F], {}), ("DecisionTreeRegressor", Xr[:F * 3 // 5], yr[:F * 3 // 5], {"criterion": "absolute_error", "max_depth": 6}), ("DecisionTreeClassifier", Xc, yc, {"max_leaf_nodes": 50}),
    ("ExtraTreeClassifier", Xc, yc, {}), ("RandomForestClassifier", Xc, yc, s), ("RandomForestRegressor", Xr[:F], yr[:F], s), ("ExtraTreesClassifier", Xc, yc, s), ("ExtraTreesRegressor", Xr[:F], yr[:F], s),
    ("BaggingClassifier", Xc[:, :20], yc, {}), ("AdaBoostClassifier", Xc, yc, {}), ("AdaBoostRegressor", Xr[:F], yr[:F], {}), ("GradientBoostingClassifier", Xc[:, :20], yc, s), ("GradientBoostingRegressor", Xr[:, :20], yr, s),
    ("HistGradientBoostingClassifier", Xc, yc, {}), ("HistGradientBoostingRegressor", Xr, yr, {}), ("HistGradientBoostingClassifier", Xm, ym, {"max_iter": 50}),
    ("HistGradientBoostingRegressor", Xr, yp, {"loss": "poisson"}), ("HistGradientBoostingRegressor", Xr, yg, {"loss": "gamma"}),
]
want = sys.argv[1].split(",") if len(sys.argv) > 1 else [""]
# Large data with a fixed number of trees, for the scaling with threads. ROWS changes nothing here.
if K == 1 and any(w.lstrip("=") in "HistGradientBoostingClassifier" for w in want):
    for n in (75000, 300000):
        CASES.append(("HistGradientBoostingClassifier", *make_classification(n, 30, n_informative=12, random_state=0), {"early_stopping": False}))
print(f"{THREADS} threads, matrices by {os.path.basename(blood.BACKEND_NAME)}, {K} times the rows, rough\n{'estimator, data, parameters':78} {'fit s: theirs':>14} {'ours':>8} {'ratio':>6} {'predict: theirs':>16} {'ours':>8} {'ratio':>6}")
for name, X, y, given in CASES:
    if not any(w == "=" + name or w in name for w in want):
        continue
    row = []
    for cls in (originals[name], adapter.CLASSES[name]):
        params = dict(given)
        if "n_jobs" in cls._parameter_constraints and cls is originals[name]:
            params["n_jobs"] = THREADS
        if "random_state" in cls._parameter_constraints:
            params["random_state"] = 0
        fits, asks = [], []
        for _ in range(5):
            t = time.perf_counter()
            m = cls(**params).fit(X, y)
            fits.append(time.perf_counter() - t)
            t = time.perf_counter()
            m.predict(X)
            asks.append(time.perf_counter() - t)
            if sum(fits) > 5:
                break
        row += [min(fits), min(asks)]
    label = f"{name} {X.shape[0]}x{X.shape[1]}{' sparse' if sp.issparse(X) else ''} " + " ".join(f"{k}={v}" for k, v in given.items())
    print(f"{label:78.78} {row[0]:14.4f} {row[2]:8.4f} {row[2] / row[0]:6.2f} {row[1]:16.4f} {row[3]:8.4f} {row[3] / row[1]:6.2f}", flush=True)
