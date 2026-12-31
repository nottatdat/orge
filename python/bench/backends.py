"""Fits with each matrix library that is installed, next to scikit-learn's, in milliseconds: the best of several repetitions. Set OMP_NUM_THREADS."""
import time
import warnings

import numpy as np
import sklearn.linear_model as S

import orge
import orge.linear_model as L

warnings.simplefilter("ignore")
r = np.random.RandomState(0)


def best(f, seconds=1.0):
    times, end = [], time.perf_counter() + seconds
    while time.perf_counter() < end or len(times) < 3:
        t = time.perf_counter()
        f()
        times.append(time.perf_counter() - t)
    return min(times) * 1e3


names = []
for name in ("builtin", "auto", "mkl"):
    try:
        with orge.config_context(backend=name):
            names.append((name, orge.backend_info()["library"]))
    except ImportError:
        pass
print(f"{orge.backend_info()['threads']} threads\n{'':46}" + "".join(f"{a if a == b else a + '=' + b:>16}" for a, b in names) + f"{'scikit-learn':>16}")
for name, params, n, p in [
    ("Ridge", {}, 200, 20), ("Ridge", {}, 20000, 50), ("Ridge", {}, 100000, 100), ("Ridge", {}, 4000, 2000), ("Ridge", {"solver": "svd"}, 5000, 300), ("RidgeCV", {}, 300, 2000),
    ("LinearRegression", {}, 20000, 50), ("BayesianRidge", {}, 5000, 300), ("ElasticNet", {"alpha": 0.1}, 20000, 200), ("LogisticRegression", {}, 20000, 50),
    ("LogisticRegression", {"solver": "newton-cholesky"}, 20000, 100), ("HuberRegressor", {}, 20000, 50),
]:
    X = r.randn(n, p)
    y = X @ r.randn(p) + r.randn(n)
    if "Logistic" in name:
        y = y > 0
    row = []
    for backend, _ in names:
        with orge.config_context(backend=backend):
            row.append(best(lambda: getattr(L, name)(**params).fit(X, y)))
    row.append(best(lambda: getattr(S, name)(**params).fit(X, y)))
    print(f"{name + ' ' + ' '.join(map(str, params.values())):32}{n:>8} x {p:<4}" + "".join(f"{v:16.2f}" for v in row))
