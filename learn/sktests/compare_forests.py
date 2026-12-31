"""Forests, bagging and AdaBoost against scikit-learn. Each side has its own random stream, so they are compared over many seeds: the score on held-out data,
the out-of-bag score and the feature importances must differ by less than 4 standard errors (or 0.002).

A setting that differs is run again with 5 times as many new seeds, and that run counts.

usage: compare_forests.py [seeds per setting]"""
import sys
import warnings

import numpy as np
import sklearn.ensemble as E
import sklearn.tree as T
from sklearn.datasets import make_classification, make_friedman1
from sklearn.model_selection import train_test_split

import adapter

warnings.filterwarnings("ignore")
originals = {n: getattr(m, n) for m in (E, T) for n in m.__all__}
adapter.load()
SEEDS = int(sys.argv[1]) if len(sys.argv) > 1 else 10


def data(classes, seed, targets=1, missing=False):
    r = np.random.RandomState(seed)
    if classes:
        X, y = make_classification(600, 10, n_classes=classes, n_informative=5, weights=[0.7] if classes == 2 else None, flip_y=0.05, random_state=seed)
    else:
        X, y = make_friedman1(600, noise=0.5, random_state=seed)
    if targets == 2:
        y = np.column_stack([y, X[:, 0] + X[:, 5] if not classes else (X[:, 0] > 0).astype(int)])
    if missing:
        X[r.rand(*X.shape) < 0.1] = np.nan
    return train_test_split(X, y, random_state=seed)


oob = {"oob_score": True}
SETTINGS = [
    ("RandomForestClassifier", 2, oob), ("RandomForestClassifier", 3, {"criterion": "entropy", "max_depth": 6}), ("RandomForestClassifier", 2, {"class_weight": "balanced_subsample", "min_samples_leaf": 3}),
    ("RandomForestClassifier", 3, {"max_samples": 0.3, **oob}), ("RandomForestClassifier", 2, {"max_leaf_nodes": 12}), ("RandomForestClassifier", 3, {"missing": True}),
    ("RandomForestRegressor", 0, oob), ("RandomForestRegressor", 0, {"max_features": 0.3, "min_samples_split": 8}), ("RandomForestRegressor", 0, {"criterion": "absolute_error", "max_depth": 5}),
    ("RandomForestRegressor", 0, {"criterion": "poisson"}), ("RandomForestRegressor", 0, {"targets": 2}), ("RandomForestRegressor", 0, {"monotonic_cst": [1, 1, 0, 1, 1, 0, 0, 0, 0, 0]}),
    ("ExtraTreesClassifier", 3, {}), ("ExtraTreesClassifier", 2, {"bootstrap": True, **oob}), ("ExtraTreesRegressor", 0, {}), ("ExtraTreesRegressor", 0, {"max_features": 3, "min_samples_leaf": 2}),
    ("ExtraTreesRegressor", 0, {"missing": True}), ("BaggingClassifier", 3, oob), ("BaggingClassifier", 2, {"max_samples": 0.5, "max_features": 0.5, "bootstrap": False}),
    ("BaggingRegressor", 0, oob), ("BaggingRegressor", 0, {"max_features": 4, "bootstrap_features": True}), ("AdaBoostClassifier", 2, {}), ("AdaBoostClassifier", 3, {"learning_rate": 0.5, "depth": 3}),
    ("AdaBoostRegressor", 0, {}), ("AdaBoostRegressor", 0, {"loss": "exponential", "depth": 6}), ("DecisionTreeClassifier", 3, {"splitter": "random"}), ("DecisionTreeRegressor", 0, {"max_features": 3}),
    ("ExtraTreeRegressor", 0, {}), ("ExtraTreeClassifier", 3, {}),
]


def run(name, classes, given, seeds):
    """Mean scores of both sides, and whether they differ by more than chance explains."""
    params = {k: v for k, v in given.items() if k not in ("targets", "missing", "depth")}
    if "Tree" not in name or name.startswith("ExtraTrees"):
        params["n_estimators"] = 50
    rows = [[], []]
    for seed in seeds:
        Xa, Xb, ya, yb = data(classes, seed, given.get("targets", 1), "missing" in given)
        for side, known in enumerate((originals, adapter.CLASSES)):
            more = {} if "depth" not in given else {"estimator": known["DecisionTree" + name[8:]](max_depth=given["depth"])}
            m = known[name](random_state=seed, **params, **more).fit(Xa, ya)
            rows[side].append((m.score(Xb, yb), getattr(m, "oob_score_", 0.0), getattr(m, "feature_importances_", np.zeros(10))))
    text, wrong = [], False
    for k in range(3):
        d = np.array([np.asarray(b[k]) - a[k] for a, b in zip(*rows)])
        error = d.std(axis=0, ddof=1) / np.sqrt(len(seeds))
        wrong |= bool(np.any(abs(d.mean(axis=0)) > np.maximum(4 * error, 0.002)))
        text.append(f"{np.max(abs(d.mean(axis=0)) / np.maximum(error, 1e-12)):.1f}" if k == 2 else f"{d.mean():+.4f} ± {error:.4f}")
    means = [np.mean([r[0] for r in side]) for side in rows]
    print(f"{f'{name} {classes} ' + ' '.join(f'{k}={v}' for k, v in given.items()):88.88} {means[0]:7.4f} {means[1]:7.4f} {text[0]:>18} {text[1]:>18} {text[2]:>20}{' <--' if wrong else ''}")
    return wrong


bad = 0
print(f"{'estimator, classes and parameters':88} {'theirs':>7} {'ours':>7} {'score difference':>18} {'out of bag':>18} {'importances: errors':>20}")
for setting in SETTINGS:
    if run(*setting, range(SEEDS)):
        # About 300 numbers are compared, so one is over the line by chance now and then. New and more data decide.
        bad += run(*setting, range(1000, 1000 + 5 * SEEDS))
sys.exit(1 if bad else 0)
